//! A throwaway Postgres for the root tests that write the explorer's tables
//! (`stream_sql.rs`, `sync_readers.rs`, `stream_kafka.rs`, `sync_bench.rs`):
//! connection and reset, table digests, and the two ways the tests drive the
//! nightly sync — a whole [`Driver`] replay ([`replay`]), or the engine and
//! the [`SqlSink`] stepped night by night ([`advance`], [`publish_observations`],
//! [`sync`]).
//!
//! Every test of a binary that uses the database takes [`lock_database`]
//! first: the tests of one binary run in parallel, and they share one
//! database. Test binaries themselves run one after the other.

use std::sync::{Mutex, MutexGuard};

use camino::Utf8Path;
use fink_fat_engine::{
    engine_config::{
        EngineConfig, kalman_context::KalmanContext, lifecycle_config::LifecycleConfig,
    },
    topocentric_kf::branching::{Branch, BranchCollection},
};
use fink_fat_io::{archive, snapshot};
use fink_fat_sql::{
    Survey,
    build::{TrajectoryRows, referenced_obs_ids},
    delta,
    lineage_tables::LineageSync,
    night_sync,
    rows::ObservationRow,
    sync_state::{self, RunPosition, SyncRecord, SyncState},
    write_bulk_tables,
};
use fink_fat_stream::{
    AlertRecord, DatabaseConfig, Driver, DriverConfig, DriverStats, ReplaySource, StreamPaths,
    sink::{FlushOutcome, SqlSink, SyncKind, SyncOutcome},
};
use photom::{
    NightId,
    observation_dataset::{ObsDataset, observation::Observation},
    photometry::Filter,
};
use postgres::{Client, GenericClient, NoTls};

use super::{database_url, night_observations};

/// Serializes the database tests of one binary (see the module doc).
static DATABASE: Mutex<()> = Mutex::new(());

/// Take the database for the rest of the test (a panicking test does not
/// poison it for the others).
pub fn lock_database() -> MutexGuard<'static, ()> {
    DATABASE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Alerts per replay batch.
pub const BATCH_SIZE: usize = 20;

/// A server nothing listens on (port 1): every connection is refused.
pub const UNREACHABLE_DATABASE_URL: &str = "postgres://finkfat:finkfat@127.0.0.1:1/finkfat_test";

/// The 6 trajectory tables, in a fixed order.
pub const TRAJECTORY_TABLES: [&str; 6] = [
    "branches",
    "kf_bank",
    "branch_observations",
    "hypotheses",
    "kf_state",
    "branch_best_state",
];

/// The 10 tables both the stream and `convert` load, in a fixed order. The
/// per-night tables are not among them: they are history, which `convert`
/// does not rebuild (see [`night_digests`]).
pub const TABLES: [&str; 10] = [
    "observations",
    "branches",
    "kf_bank",
    "branch_observations",
    "hypotheses",
    "kf_state",
    "branch_best_state",
    "archived_trajectories",
    "lineage_status",
    "lineage_overview",
];

/// Lineage class thresholds of the fixtures: their engine configurations
/// keep the default `lifecycle` section.
pub fn lifecycle() -> LifecycleConfig {
    LifecycleConfig::default()
}

/// A connection to the test database.
pub fn connect() -> Client {
    Client::connect(&database_url(), NoTls).expect("connect to the test Postgres")
}

/// Drop the tables and functions the migrations create (all those these
/// tests write), and the schemas the former nightly swap used, so each test
/// starts from an empty database.
pub fn reset_database(client: &mut Client) {
    client
        .batch_execute(
            "DROP SCHEMA IF EXISTS fink_fat_staging, fink_fat_retired CASCADE;
             DROP TABLE IF EXISTS branch_best_state, kf_state, hypotheses, branch_observations,
                 kf_bank, branches, archived_trajectories, observations, fink_fat_sync_state,
                 orbit_fit_failures, skybot_obs_status, lineage_status,
                 lineage_admin_commands, lineage_overview, night_lineage_updates,
                 night_summary, refinery_schema_history
                 CASCADE;
             DROP FUNCTION IF EXISTS fink_fat_ranked_llr(DOUBLE PRECISION);",
        )
        .expect("reset the test database");
}

/// Sink configuration pointing at `url`, retrying fast.
pub fn database(url: &str) -> DatabaseConfig {
    DatabaseConfig {
        url: Some(url.to_string()),
        connect_timeout: 2.0 / 86_400.0,
        flush_backoff_min: 3_600.0 / 86_400.0,
        flush_backoff_max: 3_600.0 / 86_400.0,
    }
}

/// The ephemeris context of `config`.
pub fn kalman_context(config: &EngineConfig) -> KalmanContext {
    fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris")
}

/// Run a whole replay of `alerts` with the sink of `database`.
pub fn replay(
    alerts: Vec<AlertRecord>,
    database: DatabaseConfig,
    config: &EngineConfig,
) -> DriverStats {
    let ctx = kalman_context(config);
    let seeding = super::seeding_context(config);
    let driver_config = DriverConfig {
        database: Some(database),
        ..DriverConfig::default()
    };
    Driver::new(
        ReplaySource::from_records(alerts, BATCH_SIZE),
        driver_config,
        &ctx,
        &seeding,
        config,
    )
    .expect("start driver")
    .run()
    .expect("replay")
}

/// Order-independent digest of every row of `table`: its row count and the
/// md5 of its sorted rows, every column included.
pub fn digest(client: &mut impl GenericClient, table: &str) -> (i64, String) {
    let row = client
        .query_one(
            &format!(
                "SELECT count(*), coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') \
                 FROM {table} t"
            ),
            &[],
        )
        .expect("digest table");
    (row.get(0), row.get(1))
}

/// [`digest`] of each trajectory table, in [`TRAJECTORY_TABLES`] order.
pub fn trajectory_digests(client: &mut impl GenericClient) -> Vec<(i64, String)> {
    TRAJECTORY_TABLES
        .iter()
        .map(|table| digest(client, table))
        .collect()
}

/// [`digest`] of each of the 10 loaded tables, in [`TABLES`] order.
pub fn table_digests(client: &mut impl GenericClient) -> Vec<(i64, String)> {
    TABLES.iter().map(|table| digest(client, table)).collect()
}

/// Order-independent digests of the per-night tables: `night_summary`
/// without its `synced_at` timestamp (different in every run), then
/// `night_lineage_updates`.
pub fn night_digests(client: &mut impl GenericClient) -> [(i64, String); 2] {
    let summaries = digest(
        client,
        "(SELECT night_id, n_received, n_accepted, n_rejected_no_object, n_rejected_cut, \
         n_rejected_unconvertible, n_rejected_duplicate, n_late, n_visits, \
         n_lineages_updated, n_new_lineages, n_trashed, n_reactivated FROM night_summary)",
    );
    [summaries, digest(client, "night_lineage_updates")]
}

/// The single `bigint` a query returns.
pub fn count(client: &mut impl GenericClient, sql: &str) -> i64 {
    client.query_one(sql, &[]).expect("count").get(0)
}

/// The record of `fink_fat_sync_state`, which the test expects to exist.
pub fn sync_state_record(client: &mut impl GenericClient) -> SyncState {
    sync_state::read_sync_state(client)
        .expect("sync state")
        .expect("a sync state record")
}

/// `fink_fat_sync_state.last_synced_night`, `None` without a record.
pub fn last_synced_night(client: &mut impl GenericClient) -> Option<i64> {
    sync_state::read_sync_state(client)
        .expect("sync state")
        .and_then(|state| state.last_synced_night)
}

/// The run recorded in `fink_fat_sync_state`.
pub fn recorded_run(client: &mut impl GenericClient) -> Option<RunPosition> {
    sync_state::read_sync_state(client)
        .expect("sync state")
        .and_then(|state| state.run)
}

/// Every `observations` row, as `convert` would read it from a parquet.
pub fn observation_rows(client: &mut impl GenericClient) -> Vec<ObservationRow> {
    client
        .query(
            "SELECT id, night_id, object_id, magnitude, mag_err, filter, mpc_code_obs, \
             ra, ra_err, dec, dec_err, mjd_tt, survey FROM observations",
            &[],
        )
        .expect("read observations")
        .iter()
        .map(|r| ObservationRow {
            id: r.get(0),
            night_id: r.get(1),
            object_id: r.get(2),
            magnitude: r.get(3),
            mag_err: r.get(4),
            filter: r.get(5),
            mpc_code_obs: r.get(6),
            ra: r.get(7),
            ra_err: r.get(8),
            dec: r.get(9),
            dec_err: r.get(10),
            mjd_tt: r.get(11),
            survey: r.get::<_, &str>(12).parse().expect("known survey"),
        })
        .collect()
}

/// The driver's final collection, with its whole archive (as `convert`
/// loads it).
pub fn final_collection<'a>(
    ctx: &'a KalmanContext,
    config: &'a EngineConfig,
) -> BranchCollection<'a, 'a> {
    let paths = StreamPaths::under(config);
    let mut collection = snapshot::load(&paths.snapshot, ctx, config).expect("load snapshot");
    collection.archived = archive::read_log(&paths.archive).expect("read archive");
    collection
}

/// Check that the 10 tables hold exactly what `convert` loads from
/// `collection` and the observations already in the database — then leave
/// them as `convert` loaded them.
pub fn assert_tables_match_convert(
    client: &mut Client,
    collection: &BranchCollection<'_, '_>,
    what: &str,
) {
    assert_tables_match_convert_with(client, collection, &lifecycle(), what);
}

/// [`assert_tables_match_convert`] for an engine configured with the class
/// thresholds `lifecycle_config`.
pub fn assert_tables_match_convert_with(
    client: &mut Client,
    collection: &BranchCollection<'_, '_>,
    lifecycle_config: &LifecycleConfig,
    what: &str,
) {
    let published = table_digests(client);
    let observations = observation_rows(client);
    write_bulk_tables(collection, lifecycle_config, &observations, &database_url())
        .expect("convert");
    let converted = table_digests(client);
    for ((table, published), converted) in TABLES.iter().zip(&published).zip(&converted) {
        assert_eq!(published, converted, "table {table}: {what} vs convert");
    }
}

/// Size of `path`, `0` when it does not exist.
pub fn file_len(path: &Utf8Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

/// `fink-fat db <args…>` on the test database: its standard output.
pub fn fink_fat_db(args: &[&str]) -> String {
    let output = assert_cmd::Command::cargo_bin("fink-fat")
        .unwrap()
        .arg("db")
        .args(args)
        .env("FINK_FAT_DATABASE_URL", database_url())
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    String::from_utf8(output).unwrap()
}

/// A new run's empty collection, as `snapshot::load_or_start` gives it.
pub fn new_run<'a>() -> BranchCollection<'a, 'a> {
    BranchCollection {
        run_id: Some(snapshot::new_run_id()),
        ..BranchCollection::empty()
    }
}

/// The run and counters of `collection`, as a sync records them.
pub fn run_position(collection: &BranchCollection<'_, '_>) -> RunPosition {
    RunPosition {
        run_id: collection.run_id.expect("a collection of a run"),
        ids: collection.ids,
    }
}

/// What a nightly sync of `collection` records.
pub fn sync_record_of(collection: &BranchCollection<'_, '_>) -> SyncRecord {
    SyncRecord {
        last_synced_night: collection.last_closed_night_id.map(|n| i64::from(n.0)),
        n_branches: collection.published_branches().count() as i64,
        n_lineages: delta::lineage_count(collection.published_branches()) as i64,
        run: Some(run_position(collection)),
    }
}

/// The lineage-table writes of a sync of `collection` (see [`lifecycle`]
/// for its class thresholds).
pub fn lineage_sync_of(collection: &BranchCollection<'_, '_>) -> LineageSync {
    LineageSync::of(collection, &lifecycle())
}

/// The trajectory-table rows of `branches`, their statistics computed from
/// the observations in the database (as the sink builds them).
pub fn build_rows(client: &mut Client, branches: &[&Branch<'_, '_>]) -> TrajectoryRows {
    let ids = referenced_obs_ids(branches);
    let obs_index = night_sync::fetch_obs_index(client, &ids).expect("observation index");
    assert_eq!(obs_index.len(), ids.len(), "every observation is published");
    TrajectoryRows::build_for(branches, &obs_index).expect("build rows")
}

/// A sink on the test database, with the outbox and archive log of
/// `config`'s storage.
pub fn open_sink(config: &EngineConfig) -> SqlSink {
    let paths = StreamPaths::under(config);
    SqlSink::open(
        &database(&database_url()),
        &paths.sql_outbox,
        &paths.archive,
    )
    .expect("open the sink")
}

/// Sync `collection` through `sink`; how it was synced.
pub fn sync(sink: &mut SqlSink, collection: &BranchCollection<'_, '_>) -> SyncKind {
    match sink.sync_night(collection, &lifecycle()) {
        SyncOutcome::Synced { kind, .. } => kind,
        other => panic!("expected a sync, got {other:?}"),
    }
}

/// The `observations` row of a fixture observation of night `night_id`
/// (its night index: these tests do not go through the stream's ingestion).
pub fn fixture_observation_row(observation: &Observation, night_id: NightId) -> ObservationRow {
    let equ = observation.equ_coord();
    let photometry = observation.photometry();
    ObservationRow {
        id: *observation.id() as i64,
        night_id: i64::from(night_id.0),
        object_id: observation.id().to_string(),
        magnitude: photometry.magnitude,
        mag_err: photometry.error,
        filter: match photometry.filter {
            Filter::Int(code) => i16::try_from(code).unwrap_or(-1),
            Filter::String(_) => -1,
        },
        mpc_code_obs: Survey::Lsst.mpc_code().into(),
        ra: equ.ra,
        ra_err: equ.ra_error,
        dec: equ.dec,
        dec_err: equ.dec_error,
        mjd_tt: observation.mjd_tt(),
        survey: Survey::Lsst,
    }
}

/// Advance `collection` through `night_id`, as `fink-fat track` does (the
/// seeding context is rebuilt from `config` each night: it is deterministic).
pub fn advance<'a>(
    collection: BranchCollection<'a, 'a>,
    obs_dataset: &ObsDataset,
    night_id: NightId,
    config: &'a EngineConfig,
    ctx: &'a KalmanContext,
) -> BranchCollection<'a, 'a> {
    let step = collection.current_step;
    collection
        .advance_one_night(
            &night_observations(obs_dataset, night_id),
            obs_dataset,
            config,
            ctx,
            &super::seeding_context(config),
            step,
            Some(night_id),
        )
        .expect("advance the fixture night")
}

/// Publish `night_id`'s observations through `sink` (forced flush). Rows
/// already in the database are skipped.
pub fn publish_observations(sink: &mut SqlSink, obs_dataset: &ObsDataset, night_id: NightId) {
    let rows = night_observations(obs_dataset, night_id)
        .into_iter()
        .map(|observation| fixture_observation_row(observation, night_id))
        .collect();
    sink.queue_observations(rows).expect("queue observations");
    let flushed = sink
        .flush(std::time::Instant::now(), true)
        .expect("flush outbox");
    assert!(
        matches!(flushed, FlushOutcome::Flushed { .. }),
        "{flushed:?}"
    );
}
