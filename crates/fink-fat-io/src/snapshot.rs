//! The branch-collection snapshot file (`branch_collection.rkyv`).
//!
//! The format (header, rkyv payload, legacy files) is the engine's: see
//! [`encode_snapshot_into`] and [`decode_snapshot`]. This module adds the
//! file side:
//!
//! * **reading** memory-maps the file instead of copying it into a heap
//!   buffer: at the scale the snapshot can reach, that copy would sit in
//!   memory for the whole (already memory-heavy) deserialization;
//! * **writing** is atomic and durable: the snapshot goes to a `.tmp`
//!   sibling that is fsynced, then renamed over the target, and the parent
//!   directory is fsynced so the rename itself survives a crash. At any
//!   instant the target holds either the previous snapshot or the new one,
//!   complete;
//! * **starting a run** ([`load_or_start`]) draws the run's [`RunId`] and
//!   persists it before anything else can record it elsewhere.

use std::{fs::File, io::BufWriter};

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    topocentric_kf::branching::{
        BranchCollection, BranchCollectionSnapshot, RunId, decode_snapshot, encode_snapshot_into,
    },
};

use crate::error::{IoError, Result};

/// Read and decode the snapshot file at `path`.
///
/// Legacy header-less files are upgraded on the fly (see
/// [`decode_snapshot`]).
///
/// # Errors
/// [`IoError::File`] when the file cannot be opened or mapped,
/// [`IoError::Snapshot`] when its header or payload is invalid.
pub fn read(path: &Utf8Path) -> Result<BranchCollectionSnapshot> {
    let file = File::open(path).map_err(IoError::file(path))?;
    // SAFETY: `path` is fink-fat's own snapshot file, not modified by any
    // other process while a run holds it open (it is only ever replaced by
    // an atomic rename, see `write`), so the mapped bytes stay valid and
    // stable for the lifetime of this read-only mapping. The mapping starts
    // on a page boundary, which gives `decode_snapshot` the 16-byte
    // alignment it needs.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(IoError::file(path))?;
    decode_snapshot(&mmap).map_err(IoError::snapshot(path))
}

/// Durably write `snapshot` to `path` (see the [module doc](self)).
///
/// # Errors
/// [`IoError::File`] when creating, syncing or renaming a file fails,
/// [`IoError::Snapshot`] when encoding or writing the snapshot fails.
pub fn write(path: &Utf8Path, snapshot: &BranchCollectionSnapshot) -> Result<()> {
    let tmp_path = Utf8PathBuf::from(format!("{path}.tmp"));
    let tmp = File::create(&tmp_path).map_err(IoError::file(&tmp_path))?;
    let file = encode_snapshot_into(snapshot, BufWriter::new(tmp))
        .map_err(IoError::snapshot(&tmp_path))?
        .into_inner()
        .map_err(|e| IoError::file(&tmp_path)(e.into_error()))?;
    file.sync_all().map_err(IoError::file(&tmp_path))?;
    drop(file);

    std::fs::rename(&tmp_path, path).map_err(IoError::file(path))?;
    sync_parent_dir(path)
}

/// Read the snapshot at `path` and rebuild its [`BranchCollection`]
/// ([`read`], then [`BranchCollection::from_snapshot`]).
///
/// # Arguments
/// * `path` – Snapshot file, usually [`EngineConfig::snapshot_path`].
/// * `kalman_context`, `engine_config` – Live context the branches are
///   reattached to, the same the caller passes to
///   [`BranchCollection::advance_one_night`].
///
/// # Errors
/// See [`read`]; a missing file is an error.
pub fn load<'ctx, 'cfg>(
    path: &Utf8Path,
    kalman_context: &'ctx KalmanContext,
    engine_config: &'cfg EngineConfig,
) -> Result<BranchCollection<'ctx, 'cfg>> {
    Ok(BranchCollection::from_snapshot(
        read(path)?,
        kalman_context,
        engine_config,
    ))
}

/// Like [`read`], but a missing file is `Ok(None)`: a run that has not
/// written a snapshot yet.
///
/// Only a *missing* file is `None`. A file that exists but cannot be read or
/// decoded is still an error, so a damaged snapshot never silently restarts
/// tracking from an empty state.
///
/// # Errors
/// See [`read`], except for a missing file.
pub fn read_if_exists(path: &Utf8Path) -> Result<Option<BranchCollectionSnapshot>> {
    match read(path) {
        Ok(snapshot) => Ok(Some(snapshot)),
        Err(IoError::File { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Like [`load`], but a missing file is a run that has not written a
/// snapshot yet: it starts from [`BranchCollection::empty`] (see
/// [`read_if_exists`]).
///
/// # Errors
/// See [`read`], except for a missing file.
pub fn load_or_empty<'ctx, 'cfg>(
    path: &Utf8Path,
    kalman_context: &'ctx KalmanContext,
    engine_config: &'cfg EngineConfig,
) -> Result<BranchCollection<'ctx, 'cfg>> {
    Ok(match read_if_exists(path)? {
        Some(snapshot) => BranchCollection::from_snapshot(snapshot, kalman_context, engine_config),
        None => BranchCollection::empty(),
    })
}

/// Like [`load_or_empty`], for a process that goes on tracking: the
/// collection always belongs to a run (see [`read_or_start`]).
///
/// # Arguments
/// * `path` – Snapshot file; its directory must exist.
/// * `kalman_context`, `engine_config` – See [`load`].
///
/// # Errors
/// See [`read_or_start`].
pub fn load_or_start<'ctx, 'cfg>(
    path: &Utf8Path,
    kalman_context: &'ctx KalmanContext,
    engine_config: &'cfg EngineConfig,
) -> Result<BranchCollection<'ctx, 'cfg>> {
    Ok(BranchCollection::from_snapshot(
        read_or_start(path)?,
        kalman_context,
        engine_config,
    ))
}

/// The snapshot at `path`, sure to carry a [`RunId`].
///
/// A snapshot that has one keeps it. Otherwise (no snapshot yet: a new
/// run; or one written before the run was persisted) a fresh one is drawn
/// ([`new_run_id`]) and the snapshot is written **at once**, before the
/// caller can publish the collection anywhere: a run id recorded in the
/// database but lost by a crash would make the next start look like
/// another run.
///
/// # Errors
/// See [`read`] (except for a missing file) and [`write()`].
pub fn read_or_start(path: &Utf8Path) -> Result<BranchCollectionSnapshot> {
    let mut snapshot =
        read_if_exists(path)?.unwrap_or_else(|| BranchCollection::empty().to_snapshot());
    if snapshot.run_id.is_none() {
        let run_id = new_run_id();
        snapshot.run_id = Some(run_id);
        write(path, &snapshot)?;
        tracing::info!(%run_id, "tracking run identified");
    }
    Ok(snapshot)
}

/// Draw the [`RunId`] of a new tracking run: a random UUID v4.
pub fn new_run_id() -> RunId {
    RunId(uuid::Uuid::new_v4().as_u128())
}

/// Durably persist `collection` to `path` ([`BranchCollection::to_snapshot`],
/// then [`write()`]).
///
/// # Errors
/// See [`write()`].
pub fn save(path: &Utf8Path, collection: &BranchCollection) -> Result<()> {
    write(path, &collection.to_snapshot())
}

/// Fsync the directory holding `path`, making a rename into it durable.
#[cfg(unix)]
fn sync_parent_dir(path: &Utf8Path) -> Result<()> {
    let dir = match path.parent() {
        Some(parent) if !parent.as_str().is_empty() => parent,
        _ => Utf8Path::new("."),
    };
    File::open(dir)
        .and_then(|dir_file| dir_file.sync_all())
        .map_err(IoError::file(dir))
}

/// Directories cannot be opened for fsync outside Unix; the rename is still
/// atomic, only its durability across a power loss is not guaranteed.
#[cfg(not(unix))]
fn sync_parent_dir(_path: &Utf8Path) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use fink_fat_engine::topocentric_kf::branching::{
        IdCounters, SNAPSHOT_FILENAME, SNAPSHOT_VERSION, SnapshotFormat, parse_snapshot_header,
    };
    use tempfile::TempDir;

    use super::*;

    fn snapshot_path(dir: &TempDir) -> Utf8PathBuf {
        Utf8PathBuf::from_path_buf(dir.path().join(SNAPSHOT_FILENAME)).unwrap()
    }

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
            pending_command_outcomes: Vec::new(),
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
    }

    #[test]
    fn a_snapshot_round_trips_through_disk() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        let snapshot = sample_snapshot();

        write(&path, &snapshot).unwrap();

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            parse_snapshot_header(&bytes),
            SnapshotFormat::Versioned {
                version: SNAPSHOT_VERSION
            }
        );
        assert!(
            !Utf8PathBuf::from(format!("{path}.tmp")).exists(),
            "the temporary file must be renamed away"
        );
        assert_same(&read(&path).unwrap(), &snapshot);
    }

    #[test]
    fn the_file_holds_exactly_the_engine_encoding() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        let snapshot = sample_snapshot();
        write(&path, &snapshot).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            encode_snapshot_into(&snapshot, Vec::new()).unwrap()
        );
    }

    #[test]
    fn rewriting_a_snapshot_replaces_it() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        write(&path, &sample_snapshot()).unwrap();
        let mut next = sample_snapshot();
        next.current_step += 1;
        next.last_closed_night_id = Some(60_313);
        write(&path, &next).unwrap();
        assert_same(&read(&path).unwrap(), &next);
    }

    #[test]
    fn a_missing_snapshot_is_a_file_error() {
        let dir = TempDir::new().unwrap();
        assert!(matches!(
            read(&snapshot_path(&dir)),
            Err(IoError::File { source, .. }) if source.kind() == std::io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn read_if_exists_tells_a_missing_snapshot_from_a_damaged_one() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        assert!(read_if_exists(&path).unwrap().is_none(), "missing file");

        write(&path, &sample_snapshot()).unwrap();
        assert_same(&read_if_exists(&path).unwrap().unwrap(), &sample_snapshot());

        std::fs::write(&path, b"FFATSNAP").unwrap();
        assert!(
            matches!(read_if_exists(&path), Err(IoError::Snapshot { .. })),
            "a damaged snapshot must not read as a missing one"
        );

        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        assert!(
            matches!(read_if_exists(&path), Err(IoError::File { .. })),
            "an unreadable path must not read as a missing one"
        );
    }

    #[test]
    fn an_orphan_temporary_file_is_ignored_then_replaced() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        let tmp_path = Utf8PathBuf::from(format!("{path}.tmp"));
        write(&path, &sample_snapshot()).unwrap();
        // A crash during the next write leaves a partial `.tmp` behind.
        std::fs::write(&tmp_path, b"FFATSNAP\x01\x00\x00\x00 partial").unwrap();

        assert_same(&read(&path).unwrap(), &sample_snapshot());

        let mut next = sample_snapshot();
        next.current_step += 1;
        write(&path, &next).unwrap();
        assert_same(&read(&path).unwrap(), &next);
        assert!(
            !tmp_path.exists(),
            "the orphan is overwritten, then renamed"
        );
    }

    #[test]
    fn errors_name_the_file() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        std::fs::write(&path, b"FFATSNAP").unwrap();
        let Err(err) = read(&path) else {
            panic!("a damaged snapshot must not decode")
        };
        let message = err.to_string();
        assert!(message.contains(path.as_str()), "{message}");
    }

    #[test]
    fn a_new_run_is_identified_and_persisted_at_once() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);

        let started = read_or_start(&path).unwrap();
        let run_id = started.run_id.expect("a run id");
        assert_eq!(started.ids, IdCounters::default());
        assert_eq!(read(&path).unwrap().run_id, Some(run_id), "persisted");

        let resumed = read_or_start(&path).unwrap();
        assert_eq!(resumed.run_id, Some(run_id), "kept across restarts");
    }

    #[test]
    fn a_snapshot_without_a_run_gets_one_and_keeps_its_state() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        let mut legacy = sample_snapshot();
        legacy.run_id = None;
        write(&path, &legacy).unwrap();

        let started = read_or_start(&path).unwrap();
        assert!(started.run_id.is_some());
        let mut expected = legacy;
        expected.run_id = started.run_id;
        assert_same(&read(&path).unwrap(), &expected);
    }

    #[test]
    fn two_runs_get_different_ids() {
        assert_ne!(new_run_id(), new_run_id());
    }

    #[test]
    fn a_damaged_snapshot_is_not_replaced_by_a_new_run() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        std::fs::write(&path, b"FFATSNAP").unwrap();
        assert!(read_or_start(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"FFATSNAP");
    }

    #[test]
    fn a_corrupt_snapshot_is_a_snapshot_error() {
        let dir = TempDir::new().unwrap();
        let path = snapshot_path(&dir);
        std::fs::write(&path, b"FFATSNAP").unwrap();
        assert!(matches!(read(&path), Err(IoError::Snapshot { .. })));
    }
}
