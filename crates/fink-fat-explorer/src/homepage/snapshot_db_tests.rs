//! The homepage's [`DataMarker`] against a real Postgres, written by the
//! writers of `fink-fat-sql` themselves: it changes with every write of the
//! trajectory tables — nightly delta (even an empty one), full rewrite,
//! reset to another run, `convert` — which is what makes the snapshot
//! refresh rebuild, and not with a mere request (`fink-fat db resync`,
//! `db adopt-run`), which writes no table.
//!
//! # Database
//!
//! A dedicated database, [`TEST_DATABASE`] (see [`crate::test_database`]),
//! with a single test: the writes it checks follow each other on one
//! record.

use fink_fat_engine::{
    engine_config::lifecycle_config::LifecycleConfig,
    topocentric_kf::branching::{BranchCollection, IdCounters, RunId},
};
use fink_fat_sql::{
    build::TrajectoryRows,
    delta::NightDelta,
    lineage_tables::LineageSync,
    night_sync,
    sync_state::{self, RunPosition, SyncRecord},
    write_bulk_tables,
};
use sqlx::PgPool;

use super::{read_data_marker, DataMarker};

/// Database recreated for this test.
const TEST_DATABASE: &str = "fink_fat_explorer_data_marker_test";

/// The marker, read through a fresh pool in its own runtime — outside of
/// which the synchronous writes of the test run.
fn marker(url: &str) -> DataMarker {
    tokio::runtime::Runtime::new()
        .expect("runtime")
        .block_on(async {
            let pool = PgPool::connect(url).await.expect("pool");
            read_data_marker(&pool).await.expect("read the marker")
        })
}

/// What a nightly sync of night `night` by run `run` records, for tables
/// left empty.
fn record(night: i64, run: u128) -> SyncRecord {
    SyncRecord {
        last_synced_night: Some(night),
        n_branches: 0,
        n_lineages: 0,
        run: Some(RunPosition {
            run_id: RunId(run),
            ids: IdCounters::default(),
        }),
    }
}

#[test]
fn the_marker_changes_with_every_write_of_the_trajectory_tables() {
    let url = crate::test_database::recreate(TEST_DATABASE);
    let mut client = postgres::Client::connect(&url, postgres::NoTls).expect("connect");
    let empty = TrajectoryRows::default();
    let nothing: NightDelta<'_, ()> = NightDelta {
        created: Vec::new(),
        removed: Vec::new(),
        mutated: Vec::new(),
    };

    let initial = marker(&url);
    assert_eq!(initial.sync_generation, 0, "no write yet");

    // Requests write no table: no rebuild.
    sync_state::request_full_resync(&mut client).expect("request a full rewrite");
    sync_state::request_reset(&mut client).expect("request a reset");
    assert_eq!(marker(&url), initial, "a request is not a write");

    // Each writer, one after the other: the marker moves every time.
    let mut previous = initial;
    let mut check = |what: &str| {
        let current = marker(&url);
        assert_eq!(
            current.sync_generation,
            previous.sync_generation + 1,
            "{what}: one more generation"
        );
        previous = current;
    };
    let no_lifecycle = LineageSync::default();
    night_sync::rewrite_trajectory_tables(&mut client, &empty, &no_lifecycle, &record(61_000, 1))
        .expect("full rewrite");
    check("full rewrite");
    night_sync::apply_night_delta(
        &mut client,
        &nothing,
        &empty,
        &no_lifecycle,
        &record(61_001, 1),
    )
    .expect("delta");
    check("empty delta");
    night_sync::reset_to_run(&mut client, &empty, &[], &no_lifecycle, &record(61_002, 2))
        .expect("reset");
    check("reset");
    write_bulk_tables(
        &BranchCollection::empty(),
        &LifecycleConfig::default(),
        &[],
        &url,
    )
    .expect("convert");
    check("convert");
}
