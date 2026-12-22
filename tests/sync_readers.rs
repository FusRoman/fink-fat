//! The nightly sync seen by the explorer: readers of the trajectory tables
//! while the stream writes them, against a real database.
//!
//! **Requires a running Postgres** and **drops the fink-fat tables** of the
//! database it points at, like `stream_sql.rs` (see `common::sql`).
//!
//! * [`a_reader_never_sees_a_half_applied_sync`]: a reader polling the
//!   tables in `REPEATABLE READ` while deltas and full rewrites are applied
//!   only ever sees a state some sync committed, and never waits on a lock.
//! * [`a_sync_never_waits_for_an_open_reader`]: a delta, a full rewrite and
//!   a reset all go through while a reader transaction holds its snapshot of
//!   the tables open, and that reader keeps seeing its snapshot.

mod common;

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use common::{
    NIGHTS_TO_FIRST_LINEAGES, load_fixture,
    sql::{
        advance, connect, count, kalman_context, lock_database, new_run, open_sink,
        publish_observations, reset_database, sync, trajectory_digests,
    },
    stream::{engine_config, storage_dir},
};
use fink_fat_engine::topocentric_kf::branching::{BranchCollection, RunId};
use fink_fat_sql::sync_state;
use fink_fat_stream::sink::{SqlSink, SyncKind};
use postgres::{Client, IsolationLevel, Transaction};

/// Longest a reader's statement may wait for a lock: the sync only takes
/// row locks, which never conflict with a `SELECT`.
const READER_LOCK_TIMEOUT: &str = "100ms";

/// Longer than any sync of the fixture, shorter than the sync's own
/// `lock_timeout` (1 min), which a sync waiting for a reader would reach.
const SYNC_DEADLINE: Duration = Duration::from_secs(30);

/// Digests of the 6 trajectory tables, by row count and content.
type Digests = Vec<(i64, String)>;

/// `fink_fat_sync_state.sync_generation`, `0` before the first write.
fn generation(client: &mut impl postgres::GenericClient) -> i64 {
    count(
        client,
        "SELECT coalesce((SELECT sync_generation FROM fink_fat_sync_state), 0)::bigint",
    )
}

/// A read-only `REPEATABLE READ` transaction: one snapshot for all its
/// statements, as the explorer's multi-query pages would need.
fn snapshot_reader(client: &mut Client) -> Transaction<'_> {
    client
        .build_transaction()
        .isolation_level(IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .expect("reader transaction")
}

/// Sync `collection` through `sink`, failing if it takes [`SYNC_DEADLINE`]
/// or more; how it was synced.
fn timed_sync(sink: &mut SqlSink, collection: &BranchCollection<'_, '_>, what: &str) -> SyncKind {
    let started = Instant::now();
    let kind = sync(sink, collection);
    assert!(
        started.elapsed() < SYNC_DEADLINE,
        "{what}: {:?}, the sync waited for the reader",
        started.elapsed()
    );
    kind
}

#[test]
fn a_reader_never_sees_a_half_applied_sync() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "reader"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    fink_fat_sql::schema::migrate(&mut client).expect("migrate");
    let mut sink = open_sink(&config);

    // What each committed generation holds, recorded by the writer.
    let mut committed: HashMap<i64, Digests> =
        HashMap::from([(generation(&mut client), trajectory_digests(&mut client))]);
    let writing = AtomicBool::new(true);

    let observed = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut client = connect();
            client
                .batch_execute(&format!("SET lock_timeout = '{READER_LOCK_TIMEOUT}'"))
                .expect("reader lock timeout");
            let mut observed = Vec::new();
            while writing.load(Ordering::Acquire) {
                let mut transaction = snapshot_reader(&mut client);
                let seen = (
                    generation(&mut transaction),
                    trajectory_digests(&mut transaction),
                );
                transaction.commit().expect("end the read");
                observed.push(seen);
            }
            observed
        });

        let mut collection = new_run();
        for &night_id in &night_ids {
            collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
            publish_observations(&mut sink, &obs_dataset, night_id);
            assert!(matches!(sync(&mut sink, &collection), SyncKind::Delta(_)));
            committed.insert(generation(&mut client), trajectory_digests(&mut client));
            sync_state::request_full_resync(&mut client).expect("request a full rewrite");
            assert_eq!(sync(&mut sink, &collection), SyncKind::Full);
            committed.insert(generation(&mut client), trajectory_digests(&mut client));
        }
        writing.store(false, Ordering::Release);
        reader.join().expect("the reader never waits on a lock")
    });

    for (generation, digests) in &observed {
        assert_eq!(
            Some(digests),
            committed.get(generation),
            "generation {generation}: the reader saw tables no sync committed"
        );
    }
    let generations: std::collections::HashSet<i64> = observed.iter().map(|(g, _)| *g).collect();
    eprintln!(
        "{} reads over {} of {} generations",
        observed.len(),
        generations.len(),
        committed.len()
    );
    assert!(
        generations.len() > 2,
        "the reader must have read while the syncs ran: {generations:?}"
    );
}

#[test]
fn a_sync_never_waits_for_an_open_reader() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "open_reader"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    // Up to the night the first lineages start, so the reader sees rows.
    let mut collection = new_run();
    for &night_id in &night_ids[..=NIGHTS_TO_FIRST_LINEAGES] {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);
        sync(&mut sink, &collection);
    }

    // An explorer query left open: its snapshot, and its share locks on the
    // 6 tables, last until it ends.
    let mut reader_client = connect();
    let mut reader = snapshot_reader(&mut reader_client);
    let seen = trajectory_digests(&mut reader);

    // A delta.
    let next_night = night_ids[NIGHTS_TO_FIRST_LINEAGES + 1];
    collection = advance(collection, &obs_dataset, next_night, &config, &ctx);
    publish_observations(&mut sink, &obs_dataset, next_night);
    assert!(matches!(
        timed_sync(&mut sink, &collection, "delta"),
        SyncKind::Delta(_)
    ));
    // A full rewrite.
    sync_state::request_full_resync(&mut client).expect("request a full rewrite");
    assert_eq!(
        timed_sync(&mut sink, &collection, "full rewrite"),
        SyncKind::Full
    );
    // A reset to another run.
    let other_run = BranchCollection {
        run_id: Some(RunId(collection.run_id.expect("a run").0 ^ 1)),
        ..collection.clone()
    };
    sync_state::request_reset(&mut client).expect("request a reset");
    assert_eq!(timed_sync(&mut sink, &other_run, "reset"), SyncKind::Reset);

    assert_eq!(
        trajectory_digests(&mut reader),
        seen,
        "the open reader keeps its snapshot"
    );
    reader.commit().expect("end the read");
    let now = trajectory_digests(&mut reader_client);
    assert_ne!(now, seen, "a new read sees the syncs");
    assert_eq!(now, trajectory_digests(&mut client));
}
