//! Append-only logs of length-prefixed `rkyv` frames: the pure encoding and
//! decoding. Reading and appending log *files* lives in `fink-fat-io`
//! (`fink_fat_io::framed_file`).
//!
//! # Format
//!
//! A log is a plain sequence of frames, each one
//!
//! ```text
//! [ u64 little-endian payload length ][ rkyv-serialized payload ]
//! ```
//!
//! with no header and no trailer, so appending a frame is a single
//! `write_all` at the end of the file and never rewrites what is already
//! there.
//!
//! # Crash tolerance
//!
//! A process killed while writing (OOM kill, power loss) can only leave a
//! *truncated last frame*: a cut length prefix, or a payload shorter than its
//! prefix announces. [`RawFrames`] stops before it and reports where the
//! valid prefix of the log ends ([`FrameBounds::valid_len`]), so a writer
//! that wants to keep appending can first cut the torn tail off. Otherwise
//! the stale prefix would swallow the next frames.
//!
//! # Users
//!
//! * the archive of closed trajectories
//!   ([`ArchivedTrajectory`](crate::topocentric_kf::branching::ArchivedTrajectory)),
//!   one frame per night;
//! * `fink-fat-stream`'s night journal (one frame per batch of alerts) and
//!   SQL outbox (one frame per batch of rows).

use rkyv::{
    Archive, Deserialize, Serialize,
    api::high::{HighDeserializer, HighSerializer, HighValidator},
    bytecheck::CheckBytes,
    rancor,
    ser::allocator::ArenaHandle,
    util::AlignedVec,
};

use crate::error::FrameError;

/// Byte length of a frame's length prefix.
pub const FRAME_PREFIX_LEN: u64 = 8;

/// Encode `value` as one complete frame: length prefix, then payload (see
/// the [module doc](self)).
///
/// # Errors
/// [`FrameError::Encode`] when `value` fails to serialize.
pub fn encode_frame<T>(value: &T) -> Result<Vec<u8>, FrameError>
where
    T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, rancor::Error>>,
{
    let payload =
        rkyv::to_bytes::<rancor::Error>(value).map_err(|e| FrameError::Encode(e.to_string()))?;
    let mut frame = Vec::with_capacity(FRAME_PREFIX_LEN as usize + payload.len());
    frame.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decode one frame `payload` (without its length prefix).
///
/// The payload is copied into an [`AlignedVec`] first: rkyv validation
/// needs it at its archive alignment, which a slice of a log buffer does
/// not guarantee (a payload starts 8 bytes after a frame of any length).
///
/// # Arguments
/// * `payload` – The frame's payload bytes.
/// * `offset` – Byte offset of the frame in its log, for the error message.
///
/// # Errors
/// [`FrameError::Decode`] when the payload fails rkyv validation.
pub fn decode_frame<T>(payload: &[u8], offset: u64) -> Result<T, FrameError>
where
    T: Archive,
    T::Archived: for<'a> CheckBytes<HighValidator<'a, rancor::Error>>
        + Deserialize<T, HighDeserializer<rancor::Error>>,
{
    let mut aligned = AlignedVec::<16>::with_capacity(payload.len());
    aligned.extend_from_slice(payload);
    rkyv::from_bytes::<T, rancor::Error>(&aligned).map_err(|e| FrameError::Decode {
        offset,
        message: e.to_string(),
    })
}

/// Where the valid prefix of a log ends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameBounds {
    /// Byte length of the valid prefix of the log: the end of the last
    /// complete frame. Equal to the log length unless [`Self::torn_tail`].
    pub valid_len: u64,
    /// Whether the log ends with a truncated frame.
    pub torn_tail: bool,
}

/// Iterator over the payloads of the complete frames of a log held in
/// memory, without decoding them.
///
/// Yields `(offset, payload)` pairs, `offset` being where the frame (its
/// length prefix) starts. Stops at the end of the log or at a torn tail;
/// [`Self::bounds`] then tells which.
#[derive(Debug, Clone)]
pub struct RawFrames<'a> {
    bytes: &'a [u8],
    /// End of the last complete frame yielded so far.
    valid_len: u64,
    /// Set once a truncated frame was met.
    torn_tail: bool,
}

impl<'a> RawFrames<'a> {
    /// Iterate the frames of the whole log `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            valid_len: 0,
            torn_tail: false,
        }
    }

    /// Valid prefix of the frames read so far. Complete once the iterator
    /// returned `None`.
    pub fn bounds(&self) -> FrameBounds {
        FrameBounds {
            valid_len: self.valid_len,
            torn_tail: self.torn_tail,
        }
    }

    /// Run through the whole log and return its [`FrameBounds`], without
    /// decoding any payload.
    pub fn scan(bytes: &'a [u8]) -> FrameBounds {
        let mut frames = Self::new(bytes);
        frames.by_ref().for_each(drop);
        frames.bounds()
    }
}

impl<'a> Iterator for RawFrames<'a> {
    type Item = (u64, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let start = self.valid_len;
        let rest = &self.bytes[start as usize..];
        if rest.is_empty() {
            return None;
        }
        let Some((prefix, rest)) = rest.split_first_chunk::<{ FRAME_PREFIX_LEN as usize }>() else {
            self.torn_tail = true;
            return None;
        };
        // A payload announced past the end of the log is a torn tail —
        // checked before slicing, so a garbage prefix never panics.
        let len = u64::from_le_bytes(*prefix);
        if len > rest.len() as u64 {
            self.torn_tail = true;
            return None;
        }
        self.valid_len = start + FRAME_PREFIX_LEN + len;
        Some((start, &rest[..len as usize]))
    }
}

/// Everything [`decode_frames`] recovered from a log.
#[derive(Debug, Clone, PartialEq)]
pub struct FramedRead<T> {
    /// Every complete frame, in the order they were appended.
    pub frames: Vec<T>,
    /// Where the valid prefix of the log ends.
    pub bounds: FrameBounds,
}

impl<T> Default for FramedRead<T> {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            bounds: FrameBounds::default(),
        }
    }
}

/// Decode every complete frame of the log `bytes` (see the
/// [module doc](self)). A truncated last frame is tolerated and reported
/// through [`FrameBounds::torn_tail`].
///
/// # Errors
/// [`FrameError::Decode`] when a *complete* frame fails rkyv validation (a
/// corrupt log, as opposed to a torn tail).
pub fn decode_frames<T>(bytes: &[u8]) -> Result<FramedRead<T>, FrameError>
where
    T: Archive,
    T::Archived: for<'a> CheckBytes<HighValidator<'a, rancor::Error>>
        + Deserialize<T, HighDeserializer<rancor::Error>>,
{
    let mut raw = RawFrames::new(bytes);
    let frames = raw
        .by_ref()
        .map(|(offset, payload)| decode_frame(payload, offset))
        .collect::<Result<_, _>>()?;
    Ok(FramedRead {
        frames,
        bounds: raw.bounds(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_of(frames: &[Vec<u64>]) -> Vec<u8> {
        frames
            .iter()
            .flat_map(|frame| encode_frame(frame).expect("encode frame"))
            .collect()
    }

    #[test]
    fn an_empty_log_has_no_frame() {
        let read = decode_frames::<Vec<u64>>(&[]).expect("decode");
        assert_eq!(read, FramedRead::default());
    }

    #[test]
    fn frames_round_trip_in_order() {
        let frames = vec![vec![1, 2, 3], vec![], vec![42]];
        let log = log_of(&frames);

        let read = decode_frames::<Vec<u64>>(&log).expect("decode");
        assert_eq!(read.frames, frames);
        assert_eq!(
            read.bounds,
            FrameBounds {
                valid_len: log.len() as u64,
                torn_tail: false
            }
        );
    }

    #[test]
    fn a_frame_is_its_length_then_its_payload() {
        let frame = encode_frame(&vec![7u64, 8]).unwrap();
        let payload = rkyv::to_bytes::<rancor::Error>(&vec![7u64, 8]).unwrap();
        assert_eq!(frame[..8], (payload.len() as u64).to_le_bytes());
        assert_eq!(&frame[8..], &payload[..]);
    }

    #[test]
    fn a_torn_tail_is_dropped_and_reported() {
        let first_len = log_of(&[vec![7, 8]]).len();
        let full = log_of(&[vec![7, 8], vec![9; 32]]);

        // Cut inside the second frame's length prefix, then inside its payload.
        for cut in [first_len + 4, full.len() - 3] {
            let read = decode_frames::<Vec<u64>>(&full[..cut]).expect("decode torn log");
            assert_eq!(read.frames, vec![vec![7, 8]], "cut at {cut}");
            assert_eq!(
                read.bounds,
                FrameBounds {
                    valid_len: first_len as u64,
                    torn_tail: true
                },
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn a_huge_announced_length_is_a_torn_tail() {
        let mut log = log_of(&[vec![1]]);
        let valid_len = log.len() as u64;
        log.extend(u64::MAX.to_le_bytes());
        log.extend([0; 4]);
        assert_eq!(
            RawFrames::scan(&log),
            FrameBounds {
                valid_len,
                torn_tail: true
            }
        );
    }

    #[test]
    fn scanning_does_not_decode_payloads() {
        let mut log = 4u64.to_le_bytes().to_vec();
        log.extend([0xFF; 4]);
        assert_eq!(
            RawFrames::scan(&log),
            FrameBounds {
                valid_len: log.len() as u64,
                torn_tail: false
            }
        );
    }

    #[test]
    fn a_complete_but_corrupt_frame_is_an_error() {
        let mut log = log_of(&[vec![1]]);
        let corrupt_offset = log.len() as u64;
        log.extend(4u64.to_le_bytes());
        log.extend([0xFF; 4]);
        assert!(matches!(
            decode_frames::<Vec<u64>>(&log),
            Err(FrameError::Decode { offset, .. }) if offset == corrupt_offset
        ));
    }
}
