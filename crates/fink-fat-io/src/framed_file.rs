//! Append-only log files of length-prefixed `rkyv` frames.
//!
//! The frame format and its crash tolerance are the engine's
//! ([`framed_log`](fink_fat_engine::framed_log)). This module reads such a log from disk
//! ([`read_all`]) and keeps one open for appending ([`Appender`]).
//!
//! # Torn tail
//!
//! A process killed mid-write leaves at most a truncated last frame.
//! Reading ignores it; [`Appender::open`] and [`Appender::open_unread`] also
//! cut it off before anything is appended, otherwise its stale length prefix
//! would swallow the next frames.

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    marker::PhantomData,
};

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::framed_log::{
    FrameBounds, FramedRead, RawFrames, decode_frames, encode_frame,
};
use rkyv::{
    Archive, Serialize,
    api::high::{HighDeserializer, HighSerializer, HighValidator},
    bytecheck::CheckBytes,
    rancor,
    ser::allocator::ArenaHandle,
    util::AlignedVec,
};

use crate::error::{IoError, Result};

/// Read the whole log at `path`, an empty buffer when it does not exist: a
/// run that has not written anything yet simply has no file.
fn read_bytes(path: &Utf8Path) -> Result<Vec<u8>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(IoError::file(path)(e)),
    }
}

/// Read and decode every complete frame of the log at `path`.
///
/// A missing file is an empty log. A truncated last frame is tolerated and
/// reported through [`FrameBounds::torn_tail`]. The whole log is
/// materialized in memory: logs are read offline or once at start-up, never
/// on the hot path.
///
/// # Errors
/// [`IoError::File`] when the file cannot be read, [`IoError::Frame`] when a
/// *complete* frame fails rkyv validation (a corrupt file, as opposed to a
/// torn tail).
pub fn read_all<T>(path: &Utf8Path) -> Result<FramedRead<T>>
where
    T: Archive,
    T::Archived: for<'a> CheckBytes<HighValidator<'a, rancor::Error>>
        + rkyv::Deserialize<T, HighDeserializer<rancor::Error>>,
{
    decode_frames(&read_bytes(path)?).map_err(IoError::frame(path))
}

/// Writer appending frames of `T` at the end of a log file.
///
/// Appends are buffered: nothing is guaranteed on disk before
/// [`Self::flush`] (in the OS) or [`Self::sync`] (on the device).
#[derive(Debug)]
pub struct Appender<T> {
    /// Log file, for error messages.
    path: Utf8PathBuf,
    /// The log, opened in append mode: every write lands at its current
    /// end, including after a [`Self::truncate`].
    writer: BufWriter<File>,
    /// Frame type; `fn(&T)` so the appender is `Send`/`Sync` whatever `T`.
    frame: PhantomData<fn(&T)>,
}

impl<T> Appender<T> {
    /// Open (or create) the log at `path` for appending, and read back its
    /// frames.
    ///
    /// A torn tail is cut off and the file fsynced before returning (see
    /// the [module doc](self#torn-tail)).
    ///
    /// # Returns
    /// The appender and every complete frame already in the log, in write
    /// order (empty for a new log).
    ///
    /// # Errors
    /// See [`read_all`]; [`IoError::File`] when the file cannot be opened or
    /// truncated.
    pub fn open(path: &Utf8Path) -> Result<(Self, Vec<T>)>
    where
        T: Archive,
        T::Archived: for<'a> CheckBytes<HighValidator<'a, rancor::Error>>
            + rkyv::Deserialize<T, HighDeserializer<rancor::Error>>,
    {
        let read = read_all::<T>(path)?;
        Ok((Self::open_at(path, read.bounds)?, read.frames))
    }

    /// Open (or create) the log at `path` for appending, without decoding
    /// its frames: for a writer that never reads its log back, like the
    /// archive of closed trajectories.
    ///
    /// The frames are still scanned to cut a torn tail (see the
    /// [module doc](self#torn-tail)).
    ///
    /// # Errors
    /// [`IoError::File`] when the file cannot be read, opened or truncated.
    pub fn open_unread(path: &Utf8Path) -> Result<Self> {
        let bounds = RawFrames::scan(&read_bytes(path)?);
        Self::open_at(path, bounds)
    }

    /// Open `path` in append mode, cutting it to `bounds.valid_len` when it
    /// ends with a torn frame.
    fn open_at(path: &Utf8Path, bounds: FrameBounds) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(IoError::file(path))?;
        if bounds.torn_tail {
            tracing::warn!(
                %path,
                valid_len = bounds.valid_len,
                "log ends with a torn frame, truncated"
            );
            file.set_len(bounds.valid_len)
                .and_then(|()| file.sync_all())
                .map_err(IoError::file(path))?;
        }
        Ok(Self {
            path: path.to_owned(),
            writer: BufWriter::new(file),
            frame: PhantomData,
        })
    }

    /// Append `value` as one frame (buffered).
    ///
    /// # Errors
    /// [`IoError::Frame`] when `value` fails to serialize, [`IoError::File`]
    /// when the write fails.
    pub fn append(&mut self, value: &T) -> Result<()>
    where
        T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, rancor::Error>>,
    {
        let frame = encode_frame(value).map_err(IoError::frame(&self.path))?;
        self.writer
            .write_all(&frame)
            .map_err(IoError::file(&self.path))
    }

    /// Hand the buffered frames to the OS: they survive a crash of the
    /// process, not of the machine.
    ///
    /// # Errors
    /// [`IoError::File`] when the write fails.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().map_err(IoError::file(&self.path))
    }

    /// Flush, then fsync: every frame appended so far is durable on return.
    ///
    /// `sync_data` (not `sync_all`): only the content and length matter, not
    /// the file's timestamps.
    ///
    /// # Errors
    /// [`IoError::File`] when the write or the sync fails.
    pub fn sync(&mut self) -> Result<()> {
        self.flush()?;
        self.writer
            .get_ref()
            .sync_data()
            .map_err(IoError::file(&self.path))
    }

    /// Empty the log durably. Buffered frames are flushed first (then
    /// truncated with the rest), so none lands *after* the truncation;
    /// because the file is in append mode, the next [`Self::append`] writes
    /// at offset 0.
    ///
    /// # Errors
    /// [`IoError::File`] when the write, the truncation or the sync fails.
    pub fn truncate(&mut self) -> Result<()> {
        self.flush()?;
        let file = self.writer.get_ref();
        file.set_len(0)
            .and_then(|()| file.sync_all())
            .map_err(IoError::file(&self.path))
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    fn log_path(dir: &TempDir) -> Utf8PathBuf {
        Utf8PathBuf::from_path_buf(dir.path().join("log.rkyvlog")).expect("utf8 tempdir")
    }

    fn file_len(path: &Utf8Path) -> u64 {
        std::fs::metadata(path).unwrap().len()
    }

    #[test]
    fn a_missing_file_is_an_empty_log() {
        let dir = TempDir::new().unwrap();
        let read = read_all::<Vec<u64>>(&log_path(&dir)).unwrap();
        assert_eq!(read, FramedRead::default());
    }

    #[test]
    fn frames_round_trip_across_reopenings() {
        let dir = TempDir::new().unwrap();
        let path = log_path(&dir);

        let (mut log, frames) = Appender::<Vec<u64>>::open(&path).unwrap();
        assert!(frames.is_empty());
        log.append(&vec![1, 2, 3]).unwrap();
        log.append(&vec![]).unwrap();
        log.sync().unwrap();
        drop(log);

        let (mut log, frames) = Appender::<Vec<u64>>::open(&path).unwrap();
        assert_eq!(frames, vec![vec![1, 2, 3], vec![]]);
        log.append(&vec![42]).unwrap();
        log.sync().unwrap();
        drop(log);

        let read = read_all::<Vec<u64>>(&path).unwrap();
        assert_eq!(read.frames, vec![vec![1, 2, 3], vec![], vec![42]]);
        assert_eq!(read.bounds.valid_len, file_len(&path));
        assert!(!read.bounds.torn_tail);
    }

    #[test]
    fn the_file_holds_exactly_the_engine_frames() {
        let dir = TempDir::new().unwrap();
        let path = log_path(&dir);
        let mut log = Appender::<Vec<u64>>::open_unread(&path).unwrap();
        log.append(&vec![7, 8]).unwrap();
        log.flush().unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            encode_frame(&vec![7u64, 8]).unwrap()
        );
    }

    #[test]
    fn a_torn_tail_is_cut_before_appending() {
        for decode in [true, false] {
            let dir = TempDir::new().unwrap();
            let path = log_path(&dir);
            let mut log = Appender::<Vec<u64>>::open_unread(&path).unwrap();
            log.append(&vec![7, 8]).unwrap();
            log.flush().unwrap();
            let first_len = file_len(&path);
            log.append(&vec![9; 32]).unwrap();
            log.flush().unwrap();
            drop(log);
            let bytes = std::fs::read(&path).unwrap();
            std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();

            let mut log = if decode {
                let (log, frames) = Appender::<Vec<u64>>::open(&path).unwrap();
                assert_eq!(frames, vec![vec![7, 8]]);
                log
            } else {
                Appender::<Vec<u64>>::open_unread(&path).unwrap()
            };
            assert_eq!(file_len(&path), first_len, "decode = {decode}");
            log.append(&vec![10]).unwrap();
            log.flush().unwrap();

            let read = read_all::<Vec<u64>>(&path).unwrap();
            assert_eq!(read.frames, vec![vec![7, 8], vec![10]]);
            assert!(!read.bounds.torn_tail);
        }
    }

    #[test]
    fn truncating_empties_the_log_and_appends_restart_at_zero() {
        let dir = TempDir::new().unwrap();
        let path = log_path(&dir);
        let (mut log, _) = Appender::<Vec<u64>>::open(&path).unwrap();
        log.append(&vec![1]).unwrap();
        log.truncate().unwrap();
        assert_eq!(file_len(&path), 0);
        log.append(&vec![2]).unwrap();
        log.sync().unwrap();
        assert_eq!(read_all::<Vec<u64>>(&path).unwrap().frames, vec![vec![2]]);
    }

    #[test]
    fn a_complete_but_corrupt_frame_is_a_frame_error() {
        let dir = TempDir::new().unwrap();
        let path = log_path(&dir);
        let mut bytes = 4u64.to_le_bytes().to_vec();
        bytes.extend([0xFF; 4]);
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            read_all::<Vec<u64>>(&path),
            Err(IoError::Frame { .. })
        ));
        assert!(
            Appender::<Vec<u64>>::open_unread(&path).is_ok(),
            "a writer that never reads back does not decode"
        );
    }
}
