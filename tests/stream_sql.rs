//! Postgres sink of `fink-fat-stream` ([`fink_fat_stream::sink`]), end to
//! end against a real database.
//!
//! **Requires a running Postgres** and **drops the fink-fat tables** of the
//! database it points at — like `sql_convert.rs`, whose instance it shares
//! (`docker compose up -d db`, or `$DATABASE_URL`, see
//! `common::database_url`). The tests of this file take a lock so they never
//! run against the database concurrently.
//!
//! * [`a_replay_publishes_what_convert_would_load`]: a replay with a
//!   database leaves the 8 tables with exactly the content `convert` loads
//!   from the same snapshot, archive and observations, with the indexes /
//!   foreign keys under their usual names.
//! * [`a_database_outage_is_caught_up_at_restart`]: a replay against an
//!   unreachable server keeps everything in the outbox; a restart with the
//!   server back publishes all of it.
//! * [`nightly_deltas_match_full_rewrites`]: night after night, the tables a
//!   delta leaves are those a full rewrite of the same state gives, every
//!   column compared.
//! * [`a_delta_repairs_diverging_tables`]: tables tampered with (a branch
//!   missing, a branch too many, an anchor changed) are brought back to the
//!   engine's state by one delta.
//! * [`a_restarted_tracker_is_refused_until_it_adopts_the_database`] — the
//!   tracker started again from an empty storage (another run, same ids)
//!   cannot sync over the tables of the previous run; after `fink-fat db
//!   adopt-run` it resets them to its run and unlinks the explorer's
//!   history.
//! * [`an_older_snapshot_of_the_run_is_refused`]: a collection behind the
//!   tables (an older snapshot of the same run) is refused, then reset on
//!   request.
//! * [`incremental_inserts_are_idempotent`].
//! * [`db_status_and_migrate_report_the_schema`]: the `fink-fat db` commands.

mod common;

use std::sync::Mutex;

use camino::Utf8Path;
use common::{
    database_url, load_fixture, night_observations,
    stream::{DIA_OBJECT_ID_OFFSET, engine_config, storage_dir, synthetic_alerts},
};
use fink_fat_ades::model::{FETCH_BRANCH_OBSERVATIONS_QUERY, RESOLVE_BEST_BRANCH_QUERY};
use fink_fat_engine::engine_config::kalman_context::KalmanContext;
use fink_fat_engine::{
    engine_config::EngineConfig,
    topocentric_kf::branching::{Branch, BranchCollection, RunId},
};
use fink_fat_io::{archive, snapshot};
use fink_fat_sql::{
    SqlError, Survey,
    build::{TrajectoryRows, referenced_obs_ids},
    delta, incremental,
    night_sync::{self, DeltaCounts},
    rows::ObservationRow,
    sync_state::{self, Divergence, RunPosition, SyncRecord},
    write_bulk_tables,
};
use fink_fat_stream::{
    AlertRecord, DatabaseConfig, Driver, DriverConfig, DriverStats, ReplaySource, StreamPaths,
    sink::{FlushOutcome, SinkFailure, SqlSink, SyncKind, SyncOutcome},
};
use photom::{
    NightId,
    observation_dataset::{ObsDataset, observation::Observation},
    photometry::Filter,
};
use postgres::{Client, NoTls};

/// Serializes the tests of this file: they share one database.
static DATABASE: Mutex<()> = Mutex::new(());

/// Alerts per replay batch.
const BATCH_SIZE: usize = 20;

/// The 6 trajectory tables, in a fixed order.
const TRAJECTORY_TABLES: [&str; 6] = [
    "branches",
    "kf_bank",
    "branch_observations",
    "hypotheses",
    "kf_state",
    "branch_best_state",
];

/// The 8 tables both writers load, in a fixed order.
const TABLES: [&str; 8] = [
    "observations",
    "branches",
    "kf_bank",
    "branch_observations",
    "hypotheses",
    "kf_state",
    "branch_best_state",
    "archived_trajectories",
];

fn connect() -> Client {
    Client::connect(&database_url(), NoTls).expect("connect to the test Postgres")
}

/// Drop the tables the migrations create (all those these tests write), so each test
/// starts from an empty database.
fn reset_database(client: &mut Client) {
    client
        .batch_execute(
            "DROP TABLE IF EXISTS branch_best_state, kf_state, hypotheses, branch_observations,
                 kf_bank, branches, archived_trajectories, observations, fink_fat_sync_state,
                 orbit_fit_failures, skybot_obs_status, refinery_schema_history
                 CASCADE;",
        )
        .expect("reset the test database");
}

/// Sink configuration pointing at `url`, retrying fast.
fn database(url: &str) -> DatabaseConfig {
    DatabaseConfig {
        url: Some(url.to_string()),
        connect_timeout: 2.0 / 86_400.0,
        flush_backoff_min: 3_600.0 / 86_400.0,
        flush_backoff_max: 3_600.0 / 86_400.0,
    }
}

/// A driver over `alerts` (batches of `batch_size`) with the sink of
/// `database`, not started.
fn sink_driver<'a>(
    alerts: Vec<AlertRecord>,
    batch_size: usize,
    database: DatabaseConfig,
    ctx: &'a KalmanContext,
    config: &'a EngineConfig,
) -> Driver<'a, 'a, ReplaySource> {
    let driver_config = DriverConfig {
        database: Some(database),
        ..DriverConfig::default()
    };
    Driver::new(
        ReplaySource::from_records(alerts, batch_size),
        driver_config,
        ctx,
        config,
    )
    .expect("start driver")
}

/// `alerts` with every `every`-th one turned into a source of a known
/// asteroid (no `DiaObject`), and the ids of those.
fn with_known_objects(alerts: Vec<AlertRecord>, every: usize) -> (Vec<AlertRecord>, Vec<i64>) {
    let mut known = Vec::new();
    let alerts = alerts
        .into_iter()
        .enumerate()
        .map(|(i, alert)| {
            if i % every == 0 {
                known.push(alert.dia_source_id);
                AlertRecord {
                    dia_object_id: None,
                    ..alert
                }
            } else {
                alert
            }
        })
        .collect();
    (alerts, known)
}

/// Every published observation carries its source as `id`, the object
/// Fink indexes it by as `object_id`, and the stream's survey.
fn assert_identifiers_published(observations: &[ObservationRow]) {
    assert!(!observations.is_empty());
    for row in observations {
        assert_eq!(
            row.object_id,
            (row.id + DIA_OBJECT_ID_OFFSET).to_string(),
            "observation {}: object_id must be its diaObjectId",
            row.id
        );
        assert_eq!(row.survey, Survey::Lsst);
        assert_eq!(row.mpc_code_obs, Survey::Lsst.mpc_code());
    }
}

/// Run a whole replay of `alerts` with the sink of `database`.
fn replay(
    alerts: Vec<AlertRecord>,
    database: DatabaseConfig,
    config: &EngineConfig,
) -> DriverStats {
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let driver_config = DriverConfig {
        database: Some(database),
        ..DriverConfig::default()
    };
    Driver::new(
        ReplaySource::from_records(alerts, BATCH_SIZE),
        driver_config,
        &ctx,
        config,
    )
    .expect("start driver")
    .run()
    .expect("replay")
}

/// Order-independent digest of every row of `table`.
fn digest(client: &mut Client, table: &str) -> (i64, String) {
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

/// `fink_fat_sync_state.last_synced_night`, `None` without a record.
fn last_synced_night(client: &mut Client) -> Option<i64> {
    sync_state::read_sync_state(client)
        .expect("sync state")
        .and_then(|state| state.last_synced_night)
}

fn count(client: &mut Client, sql: &str) -> i64 {
    client.query_one(sql, &[]).expect("count").get(0)
}

/// Every `observations` row, as `convert` would read it from a parquet.
fn observation_rows(client: &mut Client) -> Vec<ObservationRow> {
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
fn final_collection<'a>(
    ctx: &'a fink_fat_engine::engine_config::kalman_context::KalmanContext,
    config: &'a EngineConfig,
) -> BranchCollection<'a, 'a> {
    let paths = StreamPaths::under(config);
    let mut collection = snapshot::load(&paths.snapshot, ctx, config).expect("load snapshot");
    collection.archived = archive::read_log(&paths.archive).expect("read archive");
    collection
}

fn file_len(path: &Utf8Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

#[test]
fn a_replay_publishes_what_convert_would_load() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "stream"));
    let mut client = connect();
    reset_database(&mut client);

    let stats = replay(alerts.clone(), database(&database_url()), &config);
    assert_eq!(stats.n_accepted, alerts.len());
    assert_eq!(stats.n_flush_failures, 0);
    assert_eq!(stats.n_sync_failures, 0);
    assert_eq!(stats.n_nights_synced, stats.n_nights_closed);
    assert_eq!(stats.n_observations_inserted, alerts.len() as u64);
    assert!(
        stats.n_nights_closed > 1,
        "a delta must have run on non-empty tables"
    );
    assert_eq!(file_len(&StreamPaths::under(&config).sql_outbox), 0);

    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let collection = final_collection(&ctx, &config);
    let last_synced = last_synced_night(&mut client);
    assert_eq!(
        last_synced,
        collection.last_closed_night_id.map(|n| i64::from(n.0))
    );
    for (table, constraint) in [
        ("kf_bank", "kf_bank_branch_id_fkey"),
        ("branch_observations", "branch_observations_obs_id_fkey"),
        ("kf_state", "kf_state_hypothesis_id_fkey"),
    ] {
        assert_eq!(
            count(
                &mut client,
                &format!(
                    "SELECT count(*) FROM pg_constraint \
                     WHERE conname = '{constraint}' AND conrelid = 'public.{table}'::regclass"
                )
            ),
            1,
            "{constraint} on public.{table}"
        );
    }
    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public' AND indexname IN \
             ('idx_branches_lineage_designation', 'idx_branches_lineage_id', \
              'idx_hypotheses_branch_log_weight', 'idx_branch_observations_obs_id', \
              'idx_observations_object_id')"
        ),
        5
    );

    // The same state loaded by `convert` must give the same tables.
    let streamed: Vec<_> = TABLES.iter().map(|t| digest(&mut client, t)).collect();
    let observations = observation_rows(&mut client);
    assert_identifiers_published(&observations);
    write_bulk_tables(&collection, &observations, &database_url()).expect("convert");
    let converted: Vec<_> = TABLES.iter().map(|t| digest(&mut client, t)).collect();
    for ((table, streamed), converted) in TABLES.iter().zip(&streamed).zip(&converted) {
        assert_eq!(streamed, converted, "table {table}: stream vs convert");
    }

    // `convert` records itself: a new generation, no synced night.
    let state = sync_state::read_sync_state(&mut client)
        .expect("sync state")
        .expect("a record");
    assert_eq!(state.last_synced_night, None);
    assert_eq!(state.sync_generation, stats.n_nights_synced as i64 + 1);
    assert!(!state.resync_requested);
    assert_eq!(
        state.run,
        Some(run_position(&collection)),
        "the snapshot's run"
    );
}

/// Digest of each trajectory table (see [`digest`]): every column.
fn trajectory_digests(client: &mut Client) -> Vec<(i64, String)> {
    TRAJECTORY_TABLES
        .iter()
        .map(|table| digest(client, table))
        .collect()
}

/// The `observations` row of a fixture observation of night `night_id`
/// (its night index: these tests do not go through the stream's ingestion).
fn fixture_observation_row(observation: &Observation, night_id: NightId) -> ObservationRow {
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

/// Advance `collection` through `night_id`, as `fink-fat track` does.
fn advance<'a>(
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
            step,
            Some(night_id),
        )
        .expect("advance the fixture night")
}

/// Publish `night_id`'s observations through `sink` (forced flush).
fn publish_observations(sink: &mut SqlSink, obs_dataset: &ObsDataset, night_id: NightId) {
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

/// A new run's empty collection, as `snapshot::load_or_start` gives it.
fn new_run<'a>() -> BranchCollection<'a, 'a> {
    BranchCollection {
        run_id: Some(snapshot::new_run_id()),
        ..BranchCollection::empty()
    }
}

/// The run and counters of `collection`, as a sync records them.
fn run_position(collection: &BranchCollection<'_, '_>) -> RunPosition {
    RunPosition {
        run_id: collection.run_id.expect("a collection of a run"),
        ids: collection.ids,
    }
}

/// The run recorded in `fink_fat_sync_state`.
fn recorded_run(client: &mut Client) -> Option<RunPosition> {
    sync_state::read_sync_state(client)
        .expect("sync state")
        .and_then(|state| state.run)
}

/// A sink on the test database, with the outbox and archive log of
/// `config`'s storage.
fn open_sink(config: &EngineConfig) -> SqlSink {
    let paths = StreamPaths::under(config);
    SqlSink::open(
        &database(&database_url()),
        &paths.sql_outbox,
        &paths.archive,
    )
    .expect("open the sink")
}

/// Sync `collection` through `sink`; how it was synced.
fn sync(sink: &mut SqlSink, collection: &BranchCollection<'_, '_>) -> SyncKind {
    match sink.sync_night(collection) {
        SyncOutcome::Synced { kind, .. } => kind,
        other => panic!("expected a sync, got {other:?}"),
    }
}

#[test]
fn nightly_deltas_match_full_rewrites() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "delta"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    let mut totals = DeltaCounts::default();
    let mut collection = new_run();
    for &night_id in &night_ids {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);

        // Even the first night, on empty tables: unrequested, a sync is a
        // delta.
        let SyncKind::Delta(counts) = sync(&mut sink, &collection) else {
            panic!("night {}: a full rewrite nobody requested", night_id.0);
        };
        totals.created += counts.created;
        totals.removed += counts.removed;
        totals.mutated += counts.mutated;
        let by_delta = trajectory_digests(&mut client);
        assert_eq!(by_delta[0].0, collection.branches.len() as i64);

        // The same state, rewritten from scratch.
        sync_state::request_full_resync(&mut client).expect("request a full rewrite");
        assert_eq!(sync(&mut sink, &collection), SyncKind::Full);
        let by_rewrite = trajectory_digests(&mut client);
        for ((table, by_delta), by_rewrite) in
            TRAJECTORY_TABLES.iter().zip(&by_delta).zip(&by_rewrite)
        {
            assert_eq!(
                by_delta, by_rewrite,
                "night {}: table {table}, delta vs full rewrite",
                night_id.0
            );
        }
    }
    eprintln!("deltas over the fixture: {totals:?}");
    assert!(
        totals.created > 0 && totals.removed > 0,
        "the fixture must exercise inserts and deletes: {totals:?}"
    );

    let state = sync_state::read_sync_state(&mut client)
        .expect("sync state")
        .expect("a record");
    assert_eq!(state.sync_generation, 2 * night_ids.len() as i64);
    assert_eq!(
        state.last_synced_night,
        night_ids.last().map(|n| i64::from(n.0))
    );
    assert_eq!(
        count(&mut client, "SELECT n_branches FROM fink_fat_sync_state"),
        collection.branches.len() as i64
    );
    assert_eq!(
        count(&mut client, "SELECT n_lineages FROM fink_fat_sync_state"),
        delta::lineage_count(&collection.branches) as i64
    );
    assert_eq!(state.run, Some(run_position(&collection)));
    for table in TRAJECTORY_TABLES {
        assert_eq!(
            count(
                &mut client,
                &format!(
                    "SELECT count(*) FROM pg_class \
                     WHERE oid = 'public.{table}'::regclass AND relpersistence = 'p'"
                )
            ),
            1,
            "{table} must be LOGGED"
        );
    }
}

#[test]
fn a_delta_repairs_diverging_tables() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "repair"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    let mut collection = new_run();
    for &night_id in night_ids.iter().take(3) {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);
        sync(&mut sink, &collection);
    }
    let reference = trajectory_digests(&mut client);
    let [missing, moved, ..] = collection.branches.as_slice() else {
        panic!("the fixture must leave at least two branches");
    };
    let (missing, moved) = (missing.branch_id as i64, moved.branch_id as i64);

    // Diverge: one branch gone from the 6 tables, one anchor changed, one
    // branch the engine does not have.
    let mut transaction = client.transaction().expect("transaction");
    for statement in [
        "DELETE FROM branch_best_state WHERE branch_id = $1",
        "DELETE FROM kf_state WHERE hypothesis_id IN \
             (SELECT hypothesis_id FROM hypotheses WHERE branch_id = $1)",
        "DELETE FROM hypotheses WHERE branch_id = $1",
        "DELETE FROM branch_observations WHERE branch_id = $1",
        "DELETE FROM kf_bank WHERE branch_id = $1",
        "DELETE FROM branches WHERE branch_id = $1",
    ] {
        transaction.execute(statement, &[&missing]).expect("delete");
    }
    transaction
        .execute(
            "UPDATE branches SET ancestor_creation_step = ancestor_creation_step + 100 \
             WHERE branch_id = $1",
            &[&moved],
        )
        .expect("move an anchor");
    transaction
        .execute(
            "INSERT INTO branches SELECT branch_id + 1000000000000, lineage_id, \
                 parent_branch_id, ancestor_at_scan_horizon, ancestor_creation_step, \
                 last_real_update_step, n_real_updates, cumulative_llr, lineage_designation, \
                 designation, arc_length_days, n_nights, median_inter_night_dt_days, \
                 n_observations, well_sampled_nights \
             FROM branches WHERE branch_id = $1",
            &[&moved],
        )
        .expect("add a stray branch");
    transaction.commit().expect("commit");

    // One delta, computed against what the tables now hold.
    let index = night_sync::read_branch_index(&mut client).expect("read the index");
    let delta = delta::night_delta(&index, &collection.branches);
    let created_ids: Vec<i64> = delta.created.iter().map(|b| b.branch_id as i64).collect();
    assert_eq!(created_ids, [missing]);
    assert_eq!(delta.removed, [moved + 1_000_000_000_000]);
    assert_eq!(delta.mutated.len(), 1);
    assert_eq!(delta.mutated[0].0, moved);

    let created: &[&Branch] = &delta.created;
    let ids = referenced_obs_ids(created);
    let obs_index = night_sync::fetch_obs_index(&mut client, &ids).expect("observation index");
    let rows = TrajectoryRows::build_for(created, &obs_index).expect("build rows");
    let record = SyncRecord {
        last_synced_night: collection.last_closed_night_id.map(|n| i64::from(n.0)),
        n_branches: collection.branches.len() as i64,
        n_lineages: delta::lineage_count(&collection.branches) as i64,
        run: Some(run_position(&collection)),
    };
    let counts = night_sync::apply_night_delta(&mut client, &delta, &rows, &record).expect("apply");
    assert_eq!(
        counts,
        DeltaCounts {
            created: 1,
            removed: 1,
            mutated: 1
        }
    );
    assert_eq!(trajectory_digests(&mut client), reference);
}

/// `(branch_id, lineage_designation, obs_id)` of one observation of a live
/// branch in the tables.
fn some_branch_observation(client: &mut Client) -> (i64, String, i64) {
    let row = client
        .query_one(
            "SELECT b.branch_id, b.lineage_designation, bo.obs_id \
             FROM branches b JOIN branch_observations bo USING (branch_id) \
             ORDER BY b.branch_id, bo.obs_id LIMIT 1",
            &[],
        )
        .expect("a branch observation");
    (row.get(0), row.get(1), row.get(2))
}

/// Explorer history about the branch of `(branch_id, lineage_designation,
/// obs_id)`: a failed fit and a SkyBoT check, both linked by `branch_id`.
fn record_explorer_history(client: &mut Client, (branch_id, lineage, obs_id): &(i64, String, i64)) {
    client
        .execute(
            "INSERT INTO orbit_fit_failures (branch_id) VALUES ($1)",
            &[branch_id],
        )
        .expect("record a failed fit");
    client
        .execute(
            "INSERT INTO skybot_obs_status \
                 (obs_id, lineage_designation, branch_id, checked_at, radius_arcsec, hits) \
             VALUES ($1, $2, $3, now(), 10.0, '[]'::jsonb)",
            &[obs_id, lineage, branch_id],
        )
        .expect("record a SkyBoT check");
}

#[test]
fn a_restarted_tracker_is_refused_until_it_adopts_the_database() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let mut client = connect();
    reset_database(&mut client);

    // A first run publishes, and the explorer builds on its branches.
    let first_config = engine_config(&storage_dir(&tmp, "first_run"));
    let first = replay(alerts.clone(), database(&database_url()), &first_config);
    assert_eq!(first.n_sync_failures, 0);
    let first_run = recorded_run(&mut client).expect("the first run is recorded");
    let linked = some_branch_observation(&mut client);
    record_explorer_history(&mut client, &linked);
    let published = trajectory_digests(&mut client);

    // The same alerts, the storage started again from scratch: the engine
    // is deterministic, so this run hands out the very same ids — only its
    // run id tells it from the first.
    let second_config = engine_config(&storage_dir(&tmp, "second_run"));
    let refused = replay(alerts.clone(), database(&database_url()), &second_config);
    assert!(refused.n_nights_closed > 0);
    assert_eq!(refused.n_nights_synced, 0, "every sync is refused");
    assert_eq!(refused.n_sync_failures, refused.n_nights_closed);
    assert_eq!(
        trajectory_digests(&mut client),
        published,
        "tables untouched"
    );
    assert_eq!(recorded_run(&mut client), Some(first_run));
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM orbit_fit_failures"),
        1,
        "the explorer's history stays linked"
    );

    // Adopt: the next start resets the engine tables to the second run.
    fink_fat_db(&["adopt-run"]);
    let adopted = replay(Vec::new(), database(&database_url()), &second_config);
    assert_eq!(adopted.n_nights_synced, 1);
    assert_eq!(adopted.n_sync_failures, 0);

    let ctx = fink_fat_io::ephem::build_kalman_context(&second_config.kalman_shared_context)
        .expect("load the ephemeris");
    let collection = final_collection(&ctx, &second_config);
    let second_run = run_position(&collection);
    assert_ne!(second_run.run_id, first_run.run_id);
    let state = sync_state::read_sync_state(&mut client)
        .expect("sync state")
        .expect("a record");
    assert_eq!(state.run, Some(second_run));
    assert!(!state.reset_requested, "the reset clears its request");

    // The explorer's history is unlinked from the first run's branches.
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM orbit_fit_failures"),
        0
    );
    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM skybot_obs_status WHERE branch_id IS NULL"
        ),
        1,
        "the SkyBoT check is kept, unlinked"
    );

    // The engine tables are those `convert` loads from the second run.
    let reset: Vec<_> = TABLES.iter().map(|t| digest(&mut client, t)).collect();
    let observations = observation_rows(&mut client);
    write_bulk_tables(&collection, &observations, &database_url()).expect("convert");
    let converted: Vec<_> = TABLES.iter().map(|t| digest(&mut client, t)).collect();
    for ((table, reset), converted) in TABLES.iter().zip(&reset).zip(&converted) {
        assert_eq!(reset, converted, "table {table}: reset vs convert");
    }
}

#[test]
fn an_older_snapshot_of_the_run_is_refused() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "older"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    let [first, second, ..] = night_ids.as_slice() else {
        panic!("the fixture must have two nights");
    };
    let older = advance(new_run(), &obs_dataset, *first, &config, &ctx);
    publish_observations(&mut sink, &obs_dataset, *first);
    sync(&mut sink, &older);
    let newer = advance(older.clone(), &obs_dataset, *second, &config, &ctx);
    publish_observations(&mut sink, &obs_dataset, *second);
    sync(&mut sink, &newer);
    let published = trajectory_digests(&mut client);

    // The older state of the same run: refused, nothing written.
    match sink.sync_night(&older) {
        SyncOutcome::Failed(SinkFailure::Diverged(Divergence::OlderSnapshot { .. })) => {}
        other => panic!("an older snapshot must be refused, got {other:?}"),
    }
    assert_eq!(trajectory_digests(&mut client), published);
    assert_eq!(recorded_run(&mut client), Some(run_position(&newer)));

    // Another run, too.
    let other_run = BranchCollection {
        run_id: Some(RunId(newer.run_id.expect("a run").0 ^ 1)),
        ..newer.clone()
    };
    match sink.sync_night(&other_run) {
        SyncOutcome::Failed(SinkFailure::Diverged(Divergence::OtherRun { .. })) => {}
        other => panic!("another run must be refused, got {other:?}"),
    }

    // On request, the older state is reset to.
    sync_state::request_reset(&mut client).expect("request a reset");
    assert_eq!(sync(&mut sink, &older), SyncKind::Reset);
    assert_eq!(recorded_run(&mut client), Some(run_position(&older)));
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM branches"),
        older.branches.len() as i64
    );
}

#[test]
fn a_database_outage_is_caught_up_at_restart() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "outage"));
    let mut client = connect();
    reset_database(&mut client);

    // Nothing listens on port 1: every connection is refused.
    let unreachable = "postgres://finkfat:finkfat@127.0.0.1:1/finkfat_test";
    let down = replay(alerts.clone(), database(unreachable), &config);
    assert!(down.n_flush_failures > 0);
    assert_eq!(down.n_nights_synced, 0);
    assert_eq!(down.n_sync_failures, down.n_nights_closed);
    let outbox = StreamPaths::under(&config).sql_outbox;
    assert!(file_len(&outbox) > 0, "everything waits in the outbox");

    // Restart with the server back and nothing new to replay: start-up
    // flushes the outbox and publishes the snapshot.
    let up = replay(Vec::new(), database(&database_url()), &config);
    assert_eq!(up.n_nights_synced, 1);
    assert_eq!(up.n_observations_inserted, alerts.len() as u64);
    assert_eq!(file_len(&outbox), 0);

    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let collection = final_collection(&ctx, &config);
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM observations"),
        alerts.len() as i64
    );
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM branches"),
        collection.branches.len() as i64
    );
    assert_eq!(
        count(&mut client, "SELECT count(*) FROM archived_trajectories"),
        collection.archived.len() as i64
    );
    assert_eq!(
        last_synced_night(&mut client),
        collection.last_closed_night_id.map(|n| i64::from(n.0))
    );

    // Already up to date: a further restart publishes nothing.
    let again = replay(Vec::new(), database(&database_url()), &config);
    assert_eq!(again.n_nights_synced, 0);
}

#[test]
fn incremental_inserts_are_idempotent() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let mut client = connect();
    reset_database(&mut client);
    fink_fat_sql::schema::migrate(&mut client).expect("migrate");
    let mut transaction = client.transaction().expect("transaction");

    let row = |id: i64| ObservationRow {
        id,
        night_id: 61_344,
        object_id: id.to_string(),
        magnitude: 20.0,
        mag_err: 0.1,
        filter: 2,
        mpc_code_obs: Survey::Lsst.mpc_code().into(),
        ra: 1.0,
        ra_err: 1e-6,
        dec: -0.5,
        dec_err: 1e-6,
        mjd_tt: 61_345.1,
        survey: Survey::Lsst,
    };
    let first = incremental::insert_observations(&mut transaction, &[row(1), row(2), row(2)])
        .expect("first insert");
    let second = incremental::insert_observations(&mut transaction, &[row(2), row(3)])
        .expect("second insert");
    assert_eq!((first, second), (2, 1));
    let total: i64 = transaction
        .query_one("SELECT count(*) FROM observations", &[])
        .expect("count")
        .get(0);
    assert_eq!(total, 3);
}

/// `fink-fat db <args…>` on the test database: its standard output.
fn fink_fat_db(args: &[&str]) -> String {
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

#[test]
fn db_status_and_migrate_report_the_schema() {
    let _guard = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let mut client = connect();
    reset_database(&mut client);
    let status = || -> serde_json::Value {
        serde_json::from_str(&fink_fat_db(&["status", "--json"])).unwrap()
    };

    // Nothing applied, and reading the status changes nothing.
    let before = status();
    assert!(before["version"].is_null(), "{before}");
    assert_eq!(before["pending"][0], "V1__baseline");
    let history_exists: bool = client
        .query_one(
            "SELECT to_regclass('refinery_schema_history') IS NOT NULL",
            &[],
        )
        .unwrap()
        .get(0);
    assert!(!history_exists);

    assert!(fink_fat_db(&["migrate"]).contains("applied: V1__baseline"));
    assert!(fink_fat_db(&["migrate"]).contains("nothing to apply"));
    let after = status();
    assert_eq!(after["pending"].as_array().map(Vec::len), Some(0));
    assert_eq!(after["applied"], before["pending"]);

    // A database migrated by a newer binary.
    client
        .execute(
            "INSERT INTO refinery_schema_history (version, name, applied_on, checksum) \
             VALUES (9999, 'future', '2026-01-01T00:00:00Z', '1')",
            &[],
        )
        .unwrap();
    assert_eq!(
        status()["conflicts"][0],
        "V9999__future is applied but unknown to this binary"
    );
    reset_database(&mut client);
}

/// Sources of known asteroids never reach `observations`; the in-scope
/// ones all do, with both identifiers.
#[test]
fn only_in_scope_alerts_are_published_with_both_identifiers() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let (alerts, known) = with_known_objects(synthetic_alerts(&obs_dataset), 5);
    let config = engine_config(&storage_dir(&tmp, "scope"));
    let mut client = connect();
    reset_database(&mut client);

    let stats = replay(alerts.clone(), database(&database_url()), &config);
    assert_eq!(stats.n_no_dia_object, known.len());
    assert_eq!(stats.n_accepted, alerts.len() - known.len());
    assert_eq!(stats.n_observations_inserted, stats.n_accepted as u64);

    let observations = observation_rows(&mut client);
    assert_eq!(observations.len(), stats.n_accepted);
    assert_identifiers_published(&observations);
    assert!(
        observations.iter().all(|row| !known.contains(&row.id)),
        "a source of a known asteroid was published"
    );
}

/// Killed mid-night and restarted, the driver publishes the same
/// `observations` as an uninterrupted run: the journal replay and the
/// outbox keep each alert's `diaObjectId` and survey.
#[test]
fn an_interrupted_replay_publishes_the_same_identifiers() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let (alerts, _) = with_known_objects(synthetic_alerts(&obs_dataset), 7);
    let mut client = connect();

    // Reference: start to finish.
    reset_database(&mut client);
    let reference_config = engine_config(&storage_dir(&tmp, "reference"));
    replay(alerts.clone(), database(&database_url()), &reference_config);
    let reference = digest(&mut client, "observations");

    // Interrupted mid-night (batches of one alert), then restarted.
    reset_database(&mut client);
    let config = engine_config(&storage_dir(&tmp, "interrupted"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let mut first = sink_driver(alerts.clone(), 1, database(&database_url()), &ctx, &config);
    // Stop inside a night, after a few closed ones, at an arbitrary alert.
    let stop_here = |driver: &Driver<'_, '_, ReplaySource>| {
        let stats = driver.stats();
        stats.n_nights_closed >= 2 && driver.open_night_id().is_some() && stats.n_accepted % 3 == 1
    };
    while !stop_here(&first) {
        assert!(
            first.step().expect("step"),
            "stopped before the stream ended"
        );
    }
    drop(first);
    sink_driver(alerts, 1, database(&database_url()), &ctx, &config)
        .run()
        .expect("resumed run");

    assert_eq!(digest(&mut client, "observations"), reference);
    assert_identifiers_published(&observation_rows(&mut client));
}

/// The queries shared by the `fink-fat submit` CLI and the explorer's
/// lineage page and ADES export read the streamed identifiers back
/// unchanged: best branch → its observations → `survey` parsed, `object_id`
/// the `diaObjectId`, `id` the `diaSourceId` (the key `branch_observations`
/// joins on).
#[test]
fn the_shared_ades_queries_read_back_both_identifiers() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "ades"));
    let mut client = connect();
    reset_database(&mut client);
    replay(alerts, database(&database_url()), &config);

    let lineages: Vec<String> = client
        .query(
            "SELECT DISTINCT lineage_designation FROM branches \
             ORDER BY lineage_designation LIMIT 20",
            &[],
        )
        .expect("lineages")
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert!(!lineages.is_empty(), "the replay tracked lineages");

    for lineage in &lineages {
        let branch_id: i64 = client
            .query_one(RESOLVE_BEST_BRANCH_QUERY, &[lineage])
            .expect("best branch")
            .get(0);
        let rows = client
            .query(FETCH_BRANCH_OBSERVATIONS_QUERY, &[&branch_id])
            .expect("branch observations");
        assert!(!rows.is_empty(), "{lineage}: a branch has observations");
        for row in rows {
            let id: i64 = row.get("id");
            let object_id: String = row.get("object_id");
            let survey: Survey = row
                .get::<_, &str>("survey")
                .parse()
                .expect("a survey the readers know");
            assert_eq!(survey, Survey::Lsst, "{lineage}");
            assert_eq!(
                object_id,
                (id + DIA_OBJECT_ID_OFFSET).to_string(),
                "{lineage}"
            );
        }
    }
}

/// `observations.survey` accepts the two surveys only, and has no default.
#[test]
fn the_survey_column_refuses_unknown_or_missing_values() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let mut client = connect();
    reset_database(&mut client);
    fink_fat_sql::schema::migrate(&mut client).expect("migrate");

    let insert = |client: &mut Client, id: i64, survey: Option<&str>| {
        client.execute(
            "INSERT INTO observations (id, night_id, object_id, magnitude, mag_err, filter, \
             mpc_code_obs, ra, ra_err, dec, dec_err, mjd_tt, survey) \
             VALUES ($1, 1, 'obj', 20, 0.1, 2, 'X05', 1, 0, 0, 0, 61000, $2)",
            &[&id, &survey],
        )
    };
    for survey in [Survey::Ztf, Survey::Lsst] {
        let id = survey as i64 + 1;
        insert(&mut client, id, Some(survey.as_str())).expect("a known survey is accepted");
    }
    assert!(
        insert(&mut client, 10, Some("lsst")).is_err(),
        "case matters"
    );
    assert!(
        insert(&mut client, 11, Some("WISE")).is_err(),
        "unknown survey"
    );
    assert!(insert(&mut client, 12, None).is_err(), "NOT NULL");
    reset_database(&mut client);
}

/// V2 adds `survey NOT NULL` with no default: on a database still holding
/// observations of the previous schema it fails, and the whole migration
/// batch is rolled back — the database is left as it was, never half
/// migrated.
#[test]
fn the_survey_migration_refuses_a_table_with_observations() {
    let _database = DATABASE.lock().unwrap_or_else(|e| e.into_inner());
    let mut client = connect();
    reset_database(&mut client);
    // A database at the V1 schema, as a previous fink-fat left it.
    client
        .batch_execute(include_str!(
            "../crates/fink-fat-sql/sql/migrations/V1__baseline.sql"
        ))
        .expect("V1 schema");
    client
        .execute(
            "INSERT INTO observations (id, night_id, object_id, magnitude, mag_err, filter, \
             mpc_code_obs, ra, ra_err, dec, dec_err, mjd_tt) \
             VALUES (1, 1, '1', 20, 0.1, 2, 'X05', 1, 0, 0, 0, 61000)",
            &[],
        )
        .expect("a V1 observation");

    assert!(matches!(
        fink_fat_sql::schema::migrate(&mut client),
        Err(SqlError::Migration(_))
    ));
    let has_survey: bool = client
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns \
             WHERE table_name = 'observations' AND column_name = 'survey')",
            &[],
        )
        .expect("columns")
        .get(0);
    assert!(!has_survey, "the failed batch is rolled back");
    assert_eq!(count(&mut client, "SELECT count(*) FROM observations"), 1);
    reset_database(&mut client);
}
