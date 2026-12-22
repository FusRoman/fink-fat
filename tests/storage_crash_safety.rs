//! Black-box tests of the `fink-fat` CLI's state files (`fink-fat-io`):
//! what `track` and `convert` do when the storage left by a previous run is
//! torn, damaged or missing.
//!
//! Every run gets its own storage directory through `FINK_FAT__STORAGE_PATH`,
//! set on the child process only, so the tests can run concurrently.

mod common;

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use camino::Utf8PathBuf;
use common::{
    CONFIG_PATH, FIRST_NIGHT, HARD_STALE_NIGHTS, archived_hash, sorted_night_paths,
    write_combined_parquet,
};
use fink_fat_engine::topocentric_kf::branching::{ARCHIVE_LOG_FILENAME, SNAPSHOT_FILENAME};
use fink_fat_io::{archive, snapshot};
use tempfile::TempDir;

/// Nights of the first `track` run: with [`HARD_STALE_NIGHTS`], enough to
/// archive trajectories at the lineages' first gaps.
const FIRST_RUN_NIGHTS: usize = 20;

/// The `fink-fat` binary, with its storage under `storage`.
fn fink_fat(storage: &Path) -> Command {
    let mut command = Command::cargo_bin(assert_cmd::pkg_name!()).expect("binary should build");
    command.env("FINK_FAT__STORAGE_PATH", storage);
    command
}

/// `fink-fat track` over `alerts`, asserting success, with the staleness cap
/// [`HARD_STALE_NIGHTS`] (set through the environment) so that the run
/// archives trajectories at the lineages' first gaps, and the lineages of the
/// objects that leave before the fixture's end (from night 3203 on).
fn track(storage: &Path, alerts: &Path) {
    fink_fat(storage)
        .env(
            "FINK_FAT__ADVANCE_PARAMS__HARD_STALE_NIGHTS",
            HARD_STALE_NIGHTS.to_string(),
        )
        .args(["track", "--alerts"])
        .arg(alerts)
        .args(["--config", CONFIG_PATH])
        .assert()
        .success();
}

/// The two consecutive `track` inputs, each combined into one parquet under
/// `dir`: the [`FIRST_RUN_NIGHTS`] nights from [`FIRST_NIGHT`], then every
/// later night of the fixture.
///
/// The fixture's earlier nights are too sparse to start lineages early
/// enough for the first run to archive any (see [`FIRST_NIGHT`]). The second
/// run goes to the end of the fixture so that it surely archives more: the
/// objects that leave the fixture before its end stop updating their
/// lineages, which then go stale ([`HARD_STALE_NIGHTS`]).
fn two_runs(dir: &Path) -> [PathBuf; 2] {
    let nights = sorted_night_paths();
    let split = FIRST_NIGHT + FIRST_RUN_NIGHTS;
    assert!(nights.len() > split, "fixture too small");
    [(0, FIRST_NIGHT..split), (1, split..nights.len())].map(|(run, range)| {
        let path = dir.join(format!("run_{run}.parquet"));
        write_combined_parquet(&nights[range], &path);
        path
    })
}

fn utf8(path: &Path) -> Utf8PathBuf {
    Utf8PathBuf::from_path_buf(path.to_path_buf()).expect("utf8 path")
}

/// Hashes of every archived trajectory under `storage`, sorted: the order
/// of a night's batch is not part of the contract (see
/// [`common::combine_unordered`]).
fn archive_hashes(storage: &Path) -> Vec<u64> {
    let mut hashes: Vec<u64> = archive::read_log(&utf8(&storage.join(ARCHIVE_LOG_FILENAME)))
        .expect("read archive")
        .iter()
        .map(archived_hash)
        .collect();
    hashes.sort_unstable();
    hashes
}

/// A crash while `track` appended a batch leaves a truncated frame at the
/// end of the archive. The next run must cut it off before appending:
/// otherwise its stale length prefix swallows the batches written after it,
/// and they are lost to every reader.
#[test]
fn a_torn_archive_batch_does_not_swallow_the_next_run() {
    let tmp = TempDir::new().expect("tempdir");
    let [first, second] = two_runs(tmp.path());

    // Reference: two clean runs.
    let reference = tmp.path().join("reference");
    track(&reference, &first);
    let after_first = archive_hashes(&reference);
    assert!(
        !after_first.is_empty(),
        "the first run must archive trajectories for this test to mean anything"
    );
    track(&reference, &second);
    let expected = archive_hashes(&reference);
    assert!(
        expected.len() > after_first.len(),
        "the second run must archive more trajectories"
    );

    // Same runs, with a crash mid-append between them.
    let crashed = tmp.path().join("crashed");
    track(&crashed, &first);
    let archive_path = crashed.join(ARCHIVE_LOG_FILENAME);
    let mut bytes = std::fs::read(&archive_path).expect("read archive");
    let valid_len = bytes.len();
    bytes.extend(1_000_000u64.to_le_bytes());
    bytes.extend([0xAB; 64]);
    std::fs::write(&archive_path, &bytes).expect("tear the archive");
    track(&crashed, &second);

    assert_eq!(archive_hashes(&crashed), expected);
    let repaired = std::fs::read(&archive_path).expect("read archive");
    assert_eq!(
        repaired[..valid_len],
        bytes[..valid_len],
        "the complete batches are kept as they were"
    );

    let branches = |storage: &Path| {
        snapshot::read(&utf8(&storage.join(SNAPSHOT_FILENAME)))
            .expect("read snapshot")
            .branches
            .len()
    };
    assert_eq!(branches(&crashed), branches(&reference));
}

/// A snapshot that exists but cannot be decoded stops `track` with an error
/// naming it, and is left untouched. Starting from an empty collection
/// instead would silently drop every live lineage at the next write.
#[test]
fn track_refuses_a_damaged_snapshot_and_names_it() {
    let tmp = TempDir::new().expect("tempdir");
    let storage = tmp.path().join("storage");
    std::fs::create_dir_all(&storage).expect("create storage");
    let snapshot_path = storage.join(SNAPSHOT_FILENAME);
    std::fs::write(&snapshot_path, b"FFATSNAP\x01\x00\x00\x00damaged").expect("write snapshot");

    let night = &sorted_night_paths()[0];
    let output = fink_fat(&storage)
        .args(["track", "--alerts"])
        .arg(night)
        .args(["--config", CONFIG_PATH])
        .output()
        .expect("run fink-fat");

    assert!(!output.status.success(), "track must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(snapshot_path.to_str().expect("utf8 path")),
        "the error names the snapshot: {stderr}"
    );
    assert_eq!(
        std::fs::read(&snapshot_path).expect("read snapshot"),
        b"FFATSNAP\x01\x00\x00\x00damaged",
        "the damaged snapshot is not overwritten"
    );
}

/// `convert` needs a snapshot: without one it fails with a hint instead of
/// exporting an empty run.
#[test]
fn convert_without_a_snapshot_tells_to_run_track_first() {
    let tmp = TempDir::new().expect("tempdir");
    let output = fink_fat(tmp.path())
        .args(["convert", "--config", CONFIG_PATH, "--format", "parquet"])
        .output()
        .expect("run fink-fat");

    assert!(!output.status.success(), "convert must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("NoSnapshot") || stderr.contains("Snapshot file not found"),
        "{stderr}"
    );
}
