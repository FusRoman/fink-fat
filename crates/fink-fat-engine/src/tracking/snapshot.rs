//! The on-disk snapshot of a [`BranchCollection`]: its owned form
//! ([`BranchCollectionSnapshot`]) and the encoding of the file.
//!
//! # Snapshot file format
//!
//! [`encode_snapshot_into`] writes a
//! [`SNAPSHOT_HEADER_LEN`]-byte header — the [`SNAPSHOT_MAGIC`], the format
//! version ([`SNAPSHOT_VERSION`], little-endian `u32`) and zero padding —
//! followed by the rkyv-encoded [`BranchCollectionSnapshot`]. The header
//! length is a multiple of 16 so the payload keeps rkyv's alignment inside
//! the memory-mapped file.
//!
//! There is no upgrade path: a file of another version, or without the
//! magic, is refused with a clear error. Bump [`SNAPSHOT_VERSION`] at every
//! change of the snapshot's layout; the run then starts again from scratch.
//!
//! Only the encoding lives here: reading the file (memory map) and writing it
//! durably (temporary file, fsync, atomic rename) is `fink_fat_io::snapshot`.

use std::collections::HashSet;
use std::io::Write;

use photom::{NightId, observation_dataset::ObsId};

use crate::{
    error::SnapshotError,
    seeding::{SeedingState, SeedingStateSnapshot},
    tracking::{
        Branch, BranchCollection, BranchSnapshot,
        lifecycle::{AppliedCommand, TrashedLineage, TrashedLineageSnapshot},
        night_report::NightReport,
        run_id::RunId,
        session::IdCounters,
    },
};

/// Filename the [`BranchCollectionSnapshot`] is written to under
/// [`EngineConfig::storage_path_buf`](crate::engine_config::main_config::EngineConfig::storage_path_buf) — shared by `fink-fat` (the real
/// engine binary, which writes it after the last night of a run, and every
/// `--snapshot-every N` nights when that flag is set) and `fink-fat-eval`
/// (which only reads it, for `tracking_analysis --from-snapshot`).
pub const SNAPSHOT_FILENAME: &str = "branch_collection.rkyv";

/// First bytes of every snapshot file (see the
/// [module doc](self#snapshot-file-format)).
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"FFATSNAP";

/// Snapshot format version written and read by this build — the only one it
/// reads (see the [module doc](self#snapshot-file-format)).
pub const SNAPSHOT_VERSION: u32 = 7;

/// Byte length of the snapshot header: magic, version, padding.
pub const SNAPSHOT_HEADER_LEN: usize = 16;

/// Header written in front of a snapshot payload: the magic, the version
/// and zero padding.
fn snapshot_header() -> [u8; SNAPSHOT_HEADER_LEN] {
    let mut header = [0; SNAPSHOT_HEADER_LEN];
    header[..SNAPSHOT_MAGIC.len()].copy_from_slice(&SNAPSHOT_MAGIC);
    header[SNAPSHOT_MAGIC.len()..SNAPSHOT_MAGIC.len() + 4]
        .copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    header
}

/// Check the header at the start of `bytes` (the whole file is fine). Pure:
/// the payload itself is not validated.
///
/// # Errors
/// [`SnapshotError::NotASnapshot`] without the magic,
/// [`SnapshotError::TruncatedHeader`] when the file stops inside the header,
/// [`SnapshotError::UnsupportedVersion`] for another version than
/// [`SNAPSHOT_VERSION`].
fn check_snapshot_header(bytes: &[u8]) -> Result<(), SnapshotError> {
    if !bytes.starts_with(&SNAPSHOT_MAGIC) {
        return Err(SnapshotError::NotASnapshot);
    }
    let version = bytes
        .get(SNAPSHOT_MAGIC.len()..SNAPSHOT_MAGIC.len() + 4)
        .filter(|_| bytes.len() >= SNAPSHOT_HEADER_LEN)
        .ok_or(SnapshotError::TruncatedHeader)?;
    match u32::from_le_bytes(version.try_into().expect("4-byte slice")) {
        SNAPSHOT_VERSION => Ok(()),
        other => Err(SnapshotError::UnsupportedVersion(other)),
    }
}

/// Owned, borrow-free snapshot of a [`BranchCollection`], for persisting the
/// pipeline's state to disk at the end of a night and reloading it at the
/// start of the next one (see [`BranchCollection::to_snapshot`]).
///
/// Neither the ephemeris nor the engine configuration are part of the
/// snapshot: the branches hold no reference to them.
///
/// On disk it is framed by a versioned header (see the
/// [module doc](self#snapshot-file-format)); this struct is the payload of
/// format [`SNAPSHOT_VERSION`].
#[derive(Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BranchCollectionSnapshot {
    pub branches: Vec<BranchSnapshot>,
    pub last_night_consumed_then_pruned_ids: HashSet<ObsId>,
    pub current_step: usize,
    /// See [`BranchCollection::ids`].
    pub ids: IdCounters,
    /// See [`BranchCollection::last_closed_night_id`], as its raw `u32`.
    pub last_closed_night_id: Option<u32>,
    /// See [`BranchCollection::run_id`].
    pub run_id: Option<RunId>,
    /// See [`BranchCollection::trashed`].
    pub trashed: Vec<TrashedLineageSnapshot>,
    /// See [`BranchCollection::pending_command_outcomes`].
    pub pending_command_outcomes: Vec<AppliedCommand>,
    /// See [`BranchCollection::pending_night_reports`].
    pub pending_night_reports: Vec<NightReport>,
    /// See [`BranchCollection::seeding`].
    pub seeding: SeedingStateSnapshot,
}

/// Decode a whole snapshot file's `bytes`.
///
/// `bytes` must start on a 16-byte boundary (true of a memory map) so the
/// payload keeps rkyv's alignment.
///
/// # Errors
/// [`SnapshotError::NotASnapshot`] without the magic,
/// [`SnapshotError::TruncatedHeader`] when the file stops inside the header,
/// [`SnapshotError::UnsupportedVersion`] for another version than
/// [`SNAPSHOT_VERSION`], [`SnapshotError::Decode`] when the payload fails
/// rkyv validation.
pub fn decode_snapshot(bytes: &[u8]) -> Result<BranchCollectionSnapshot, SnapshotError> {
    check_snapshot_header(bytes)?;
    rkyv::from_bytes::<BranchCollectionSnapshot, rkyv::rancor::Error>(&bytes[SNAPSHOT_HEADER_LEN..])
        .map_err(|e| SnapshotError::Decode(e.to_string()))
}

/// Encode `snapshot` into `writer` in the current format
/// ([`SNAPSHOT_VERSION`]): the header, then the rkyv payload (see the
/// [module doc](self#snapshot-file-format)).
///
/// The payload is streamed into `writer` instead of first materializing the
/// whole serialized buffer on the heap (a multi-GB allocation at scale).
/// The caller owns buffering and durability: wrap a file in a `BufWriter`,
/// and fsync it once this returns.
///
/// # Arguments
/// * `snapshot` – The collection state to encode.
/// * `writer` – Destination, positioned where the snapshot starts.
///
/// # Returns
/// `writer`, handed back so the caller can flush and sync it.
///
/// # Errors
/// [`SnapshotError::Write`] when writing the header fails,
/// [`SnapshotError::Encode`] when serializing (or writing) the payload fails.
pub fn encode_snapshot_into<W: Write>(
    snapshot: &BranchCollectionSnapshot,
    mut writer: W,
) -> Result<W, SnapshotError> {
    writer
        .write_all(&snapshot_header())
        .map_err(SnapshotError::Write)?;
    Ok(rkyv::api::high::to_bytes_in::<_, rkyv::rancor::Error>(
        snapshot,
        rkyv::ser::writer::IoWriter::new(writer),
    )
    .map_err(|e| SnapshotError::Encode(e.to_string()))?
    .into_inner())
}

impl BranchCollection {
    /// Convert to an owned, borrow-free snapshot suitable for on-disk
    /// persistence (see [`BranchCollectionSnapshot`] and
    /// [`encode_snapshot_into`]).
    pub fn to_snapshot(&self) -> BranchCollectionSnapshot {
        BranchCollectionSnapshot {
            branches: self.branches.iter().map(Branch::to_snapshot).collect(),
            last_night_consumed_then_pruned_ids: self.last_night_consumed_then_pruned_ids.clone(),
            current_step: self.current_step,
            ids: self.ids,
            last_closed_night_id: self.last_closed_night_id.map(u32::from),
            run_id: self.run_id,
            trashed: self
                .trashed
                .iter()
                .map(TrashedLineage::to_snapshot)
                .collect(),
            pending_command_outcomes: self.pending_command_outcomes.clone(),
            pending_night_reports: self.pending_night_reports.clone(),
            seeding: self.seeding.to_snapshot(),
        }
    }

    /// Rebuild a full [`BranchCollection`] from a snapshot previously
    /// produced by [`Self::to_snapshot`].
    ///
    /// # Errors
    /// [`SnapshotError::Seeding`] when the seeding state of the snapshot is
    /// inconsistent.
    pub fn from_snapshot(snapshot: BranchCollectionSnapshot) -> Result<Self, SnapshotError> {
        let seeding =
            SeedingState::from_snapshot(snapshot.seeding).map_err(SnapshotError::Seeding)?;
        Ok(Self {
            branches: snapshot
                .branches
                .into_iter()
                .map(Branch::from_snapshot)
                .collect(),
            last_night_consumed_then_pruned_ids: snapshot.last_night_consumed_then_pruned_ids,
            last_night_gate_records: Vec::new(),
            current_step: snapshot.current_step,
            ids: snapshot.ids,
            run_id: snapshot.run_id,
            last_closed_night_id: snapshot.last_closed_night_id.map(NightId),
            // Archived trajectories no longer round-trip through the
            // snapshot (see `BranchCollection::archived`'s doc) — a run
            // resuming from this snapshot has no need for its prior
            // archive, which lives entirely in the separate append-only log
            // instead.
            archived: Vec::new(),
            trashed: snapshot
                .trashed
                .into_iter()
                .map(TrashedLineage::from_snapshot)
                .collect(),
            pending_command_outcomes: snapshot.pending_command_outcomes,
            last_night_report: None,
            pending_night_reports: snapshot.pending_night_reports,
            seeding,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::{
        BranchId,
        lifecycle::{CommandOutcome, LifecycleMark},
        night_report::{AlertCounts, LineageNightUpdate},
    };

    /// Branch-free snapshot carrying distinctive values in every other field.
    fn sample_snapshot() -> BranchCollectionSnapshot {
        BranchCollectionSnapshot {
            branches: Vec::new(),
            last_night_consumed_then_pruned_ids: HashSet::from([3, 9]),
            current_step: 12,
            ids: IdCounters {
                next_branch_id: 1_000,
                next_lineage_id: 77,
            },
            last_closed_night_id: Some(60_312),
            run_id: Some(RunId(0xfeed)),
            trashed: Vec::new(),
            pending_command_outcomes: vec![AppliedCommand {
                command_id: 42,
                outcome: CommandOutcome::Reactivated,
                applied_at: LifecycleMark::new(11, Some(NightId(60_311))),
            }],
            pending_night_reports: vec![NightReport {
                night_id: Some(60_311),
                step: 11,
                n_visits: 40,
                lineages: vec![LineageNightUpdate {
                    lineage_id: 76,
                    lineage_designation: BranchId("L76".into()),
                    is_new: true,
                }],
                n_trashed: 2,
                n_reactivated: 1,
                alerts: AlertCounts {
                    n_received: 9,
                    n_accepted: 5,
                    n_rejected_no_object: 1,
                    n_rejected_cut: 1,
                    n_rejected_unconvertible: 0,
                    n_rejected_duplicate: 1,
                    n_late: 1,
                },
            }],
            seeding: SeedingStateSnapshot::default(),
        }
    }

    fn assert_same(a: &BranchCollectionSnapshot, b: &BranchCollectionSnapshot) {
        assert_eq!(a.branches.len(), b.branches.len());
        assert_eq!(
            a.last_night_consumed_then_pruned_ids,
            b.last_night_consumed_then_pruned_ids
        );
        assert_eq!(a.current_step, b.current_step);
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.last_closed_night_id, b.last_closed_night_id);
        assert_eq!(a.run_id, b.run_id);
        assert_eq!(a.trashed.len(), b.trashed.len());
        assert_eq!(a.pending_command_outcomes, b.pending_command_outcomes);
        assert_eq!(a.pending_night_reports, b.pending_night_reports);
    }

    #[test]
    fn the_header_carries_the_magic_and_the_version() {
        let header = snapshot_header();
        assert!(check_snapshot_header(&header).is_ok());
        assert_eq!(&header[..8], &SNAPSHOT_MAGIC);
        assert_eq!(&header[12..], &[0; 4], "padding must be zeroed");
    }

    #[test]
    fn bytes_without_magic_are_refused() {
        for bytes in [&[][..], &[0xAB; 64][..]] {
            assert!(matches!(
                decode_snapshot(bytes),
                Err(SnapshotError::NotASnapshot)
            ));
        }
    }

    #[test]
    fn magic_with_short_header_is_truncated() {
        let header = snapshot_header();
        for len in [SNAPSHOT_MAGIC.len(), SNAPSHOT_HEADER_LEN - 1] {
            assert!(matches!(
                check_snapshot_header(&header[..len]),
                Err(SnapshotError::TruncatedHeader)
            ));
        }
    }

    #[test]
    fn another_version_is_refused() {
        let mut header = snapshot_header();
        header[8..12].copy_from_slice(&(SNAPSHOT_VERSION - 1).to_le_bytes());
        assert!(matches!(
            decode_snapshot(&header),
            Err(SnapshotError::UnsupportedVersion(v)) if v == SNAPSHOT_VERSION - 1
        ));
    }

    /// `bytes` copied to a 16-byte-aligned buffer, as a memory map is.
    fn aligned(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
        let mut out = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        out.extend_from_slice(bytes);
        out
    }

    #[test]
    fn a_snapshot_round_trips_through_encoding() {
        let snapshot = sample_snapshot();
        let bytes = encode_snapshot_into(&snapshot, Vec::new()).unwrap();
        assert!(check_snapshot_header(&bytes).is_ok());
        assert_same(&decode_snapshot(&aligned(&bytes)).unwrap(), &snapshot);
    }

    #[test]
    fn the_payload_follows_the_header_unchanged() {
        let snapshot = sample_snapshot();
        let bytes = encode_snapshot_into(&snapshot, Vec::new()).unwrap();
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&snapshot).unwrap();
        assert_eq!(&bytes[..SNAPSHOT_HEADER_LEN], &snapshot_header());
        assert_eq!(&bytes[SNAPSHOT_HEADER_LEN..], &payload[..]);
    }
}
