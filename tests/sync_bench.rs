//! Cost of the nightly sync, delta versus full rewrite, night after night,
//! and of one `convert` of the final state: the durations and WAL volumes
//! to report with the incremental sync.
//!
//! **Ignored by default**, and like `stream_sql.rs` it **drops the fink-fat
//! tables** of the test Postgres (see `common::sql`). Run it in release, the
//! engine dominates the run time otherwise:
//!
//! ```text
//! cargo test --release --test sync_bench -- --ignored --nocapture
//! ```
//!
//! What it replays, by environment variable:
//!
//! * `FINK_FAT_SYNC_BENCH_DATA` — the observations: a directory of
//!   `night_id_<n>.parquet` files (the layout of `tests/data`), or a single
//!   parquet in the input format of `fink-fat track`. Default: `tests/data`,
//!   a small fixture (tens of live branches), where most branches are
//!   replaced every night and a delta costs nearly a full rewrite.
//! * `FINK_FAT_SYNC_BENCH_CONFIG` — the engine configuration suited to those
//!   observations (its `storage_path` is replaced by a temporary
//!   directory). Default: `tests/config.yaml`.
//! * `FINK_FAT_SYNC_BENCH_NIGHTS` — at most this many nights, the first
//!   ones. Default: all of them.
//!
//! The WAL volume is measured on the whole server (`pg_current_wal_lsn`):
//! run it on a server nothing else writes to.

mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use camino::Utf8Path;
use common::{
    database_url, load_night_files, load_nights, load_observations, sorted_night_paths_in,
    sql::{
        TRAJECTORY_TABLES, advance, connect, count, kalman_context, lifecycle, lock_database,
        new_run, observation_rows, open_sink, publish_observations, reset_database, sync,
    },
    stream::{engine_config, engine_config_from, storage_dir},
};
use fink_fat_sql::{night_sync::DeltaCounts, sync_state, write_bulk_tables};
use fink_fat_stream::sink::SyncKind;
use photom::{NightId, observation_dataset::ObsDataset};
use postgres::Client;
use tempfile::TempDir;

/// Environment variable naming the observations to replay.
const DATA_ENV: &str = "FINK_FAT_SYNC_BENCH_DATA";
/// Environment variable naming the engine configuration.
const CONFIG_ENV: &str = "FINK_FAT_SYNC_BENCH_CONFIG";
/// Environment variable limiting the nights replayed.
const NIGHTS_ENV: &str = "FINK_FAT_SYNC_BENCH_NIGHTS";

/// The first `n_nights` nights of the observations of [`DATA_ENV`] (see the
/// module doc), with their night ids in chronological order. The
/// [`TempDir`] must outlive the dataset; it also holds the engine storage.
fn bench_dataset(n_nights: usize) -> (TempDir, ObsDataset, Vec<NightId>) {
    let Some(data) = std::env::var_os(DATA_ENV).map(PathBuf::from) else {
        return load_nights(n_nights);
    };
    let (tmp, obs_dataset, mut night_ids) = if data.is_dir() {
        let paths: Vec<PathBuf> = sorted_night_paths_in(&data)
            .into_iter()
            .take(n_nights)
            .collect();
        assert!(
            !paths.is_empty(),
            "{DATA_ENV}: no night_id_<n>.parquet in {}",
            data.display()
        );
        load_night_files(&paths)
    } else {
        let (obs_dataset, night_ids) = load_observations(Path::new(&data));
        (TempDir::new().expect("tempdir"), obs_dataset, night_ids)
    };
    night_ids.truncate(n_nights);
    (tmp, obs_dataset, night_ids)
}

/// How long a write took and how much WAL it produced.
#[derive(Debug, Clone, Copy, Default)]
struct Cost {
    duration: Duration,
    wal_bytes: i64,
}

impl std::ops::AddAssign for Cost {
    fn add_assign(&mut self, other: Self) {
        self.duration += other.duration;
        self.wal_bytes += other.wal_bytes;
    }
}

impl std::fmt::Display for Cost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:>9.1} ms {:>10.1} kB",
            self.duration.as_secs_f64() * 1e3,
            self.wal_bytes as f64 / 1e3
        )
    }
}

/// Run `write`, measuring its [`Cost`] (the WAL position is read on
/// `client`, before and after).
fn measured<T>(client: &mut Client, write: impl FnOnce() -> T) -> (T, Cost) {
    let lsn: String = client
        .query_one("SELECT pg_current_wal_lsn()::text", &[])
        .expect("WAL position")
        .get(0);
    let started = Instant::now();
    let result = write();
    let duration = started.elapsed();
    let wal_bytes = count(
        client,
        &format!("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), '{lsn}'::pg_lsn)::bigint"),
    );
    (
        result,
        Cost {
            duration,
            wal_bytes,
        },
    )
}

/// Rows of the 6 trajectory tables.
fn trajectory_rows(client: &mut Client) -> i64 {
    TRAJECTORY_TABLES
        .iter()
        .map(|table| count(client, &format!("SELECT count(*) FROM {table}")))
        .sum()
}

#[test]
#[ignore = "benchmark: cargo test --release --test sync_bench -- --ignored --nocapture"]
fn delta_and_full_rewrite_cost_per_night() {
    let _database = lock_database();
    let n_nights = std::env::var(NIGHTS_ENV).map_or(usize::MAX, |n| {
        n.parse()
            .unwrap_or_else(|_| panic!("{NIGHTS_ENV}: a number"))
    });
    let (tmp, obs_dataset, night_ids) = bench_dataset(n_nights);
    let storage = storage_dir(&tmp, "bench");
    let config = match std::env::var(CONFIG_ENV) {
        Ok(path) => engine_config_from(Utf8Path::new(&path), &storage),
        Err(_) => engine_config(&storage),
    };
    println!(
        "{} nights from {}",
        night_ids.len(),
        std::env::var(DATA_ENV).as_deref().unwrap_or("tests/data")
    );
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    println!(
        "{:>6} {:>8} {:>9} {:>8} {:>8} {:>8} {:>24} {:>24}",
        "night", "branches", "rows", "created", "removed", "mutated", "delta", "full rewrite"
    );
    let (mut delta_total, mut full_total) = (Cost::default(), Cost::default());
    let mut counts_total = DeltaCounts::default();
    let mut collection = new_run();
    for &night_id in &night_ids {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);

        let (kind, delta) = measured(&mut client, || sync(&mut sink, &collection));
        let SyncKind::Delta(counts) = kind else {
            panic!("night {}: expected a delta, got {kind:?}", night_id.0);
        };
        sync_state::request_full_resync(&mut client).expect("request a full rewrite");
        let (kind, full) = measured(&mut client, || sync(&mut sink, &collection));
        assert_eq!(kind, SyncKind::Full);

        println!(
            "{:>6} {:>8} {:>9} {:>8} {:>8} {:>8} {delta} {full}",
            night_id.0,
            collection.branches.len(),
            trajectory_rows(&mut client),
            counts.created,
            counts.removed,
            counts.mutated,
        );
        delta_total += delta;
        full_total += full;
        counts_total.created += counts.created;
        counts_total.removed += counts.removed;
        counts_total.mutated += counts.mutated;
    }

    let observations = observation_rows(&mut client);
    let (converted, convert) = measured(&mut client, || {
        write_bulk_tables(&collection, &lifecycle(), &observations, &database_url())
    });
    converted.expect("convert");

    println!("\n{} nights, branches {counts_total:?}", night_ids.len());
    println!("delta, total:        {delta_total}");
    println!("full rewrite, total: {full_total}");
    println!(
        "full / delta:        {:.1}× the time, {:.1}× the WAL",
        full_total.duration.as_secs_f64() / delta_total.duration.as_secs_f64(),
        full_total.wal_bytes as f64 / delta_total.wal_bytes.max(1) as f64
    );
    println!("convert, final state: {convert}");
}
