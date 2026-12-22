//! Postgres sink of `fink-fat-stream` ([`fink_fat_stream::sink`]), end to
//! end against a real database.
//!
//! **Requires a running Postgres** and **drops the fink-fat tables** of the
//! database it points at — like `sql_convert.rs`, whose instance it shares
//! (`docker compose up -d db`, or `$DATABASE_URL`, see
//! `common::database_url`). The tests of this file take a lock so they never
//! run against the database concurrently (see `common::sql`).
//!
//! What a replay publishes:
//!
//! * [`a_replay_publishes_what_convert_would_load`]: a replay with a
//!   database leaves the 8 loaded tables, `lineage_status` and
//!   `lineage_overview` with exactly
//!   the content `convert` loads from the same snapshot, archive and
//!   observations, with the indexes /
//!   foreign keys under their usual names.
//! * [`a_database_outage_is_caught_up_at_restart`]: a replay against an
//!   unreachable server keeps everything in the outbox; a restart with the
//!   server back publishes all of it.
//!
//! The nightly sync, delta or rewrite:
//!
//! * [`nightly_deltas_match_full_rewrites`]: night after night, the tables a
//!   delta leaves are those a full rewrite of the same state gives, every
//!   column compared.
//! * [`a_delta_repairs_diverging_tables`]: tables tampered with (a branch
//!   missing, a branch too many, an anchor changed) are brought back to the
//!   engine's state by one delta.
//! * [`an_empty_delta_only_advances_the_record`].
//! * [`a_converted_older_snapshot_is_caught_up_by_a_delta`]: `convert`, then
//!   the stream, further on in the same run.
//! * [`db_resync_rewrites_the_tables_at_the_next_start_up`]: the `fink-fat
//!   db resync` command, through the binary.
//!
//! Failures, all-or-nothing:
//!
//! * [`a_failed_delta_leaves_the_tables_and_the_record_untouched`],
//!   [`a_failed_rewrite_keeps_the_resync_request`],
//!   [`a_failed_reset_keeps_the_explorer_history_linked`]: an observation a
//!   written branch references is missing — caught before any write by the
//!   sink, or by the foreign key in the middle of the transaction, which is
//!   then rolled back whole; the next sync after the repair succeeds.
//!
//! Another tracking run:
//!
//! * [`a_restarted_tracker_is_refused_until_it_adopts_the_database`] — the
//!   tracker started again from an empty storage (another run, same ids)
//!   cannot sync over the tables of the previous run; after `fink-fat db
//!   adopt-run` it resets them to its run and unlinks the explorer's
//!   history.
//! * [`an_older_snapshot_of_the_run_is_refused`]: a collection behind the
//!   tables (an older snapshot of the same run) is refused, then reset on
//!   request.
//!
//! Schema and identifiers:
//!
//! * [`the_v3_migration_upgrades_a_v2_database_with_data`]: a database as
//!   fink-fat left it at schema V2 (old trajectory tables, a staging schema,
//!   observations and archives) is migrated by the stream's start-up, whose
//!   first sync fills the new tables.
//! * [`incremental_inserts_are_idempotent`].
//! * [`db_status_and_migrate_report_the_schema`]: the `fink-fat db` commands.
//! * the identifier and survey tests at the end of the file.

mod common;

use std::collections::HashSet;

use common::{
    NIGHTS_TO_FIRST_LINEAGES, database_url, load_fixture, night_observations, seeding_context,
    sql::{
        TRAJECTORY_TABLES, UNREACHABLE_DATABASE_URL, advance, assert_tables_match_convert,
        build_rows, connect, count, database, digest, file_len, final_collection, fink_fat_db,
        kalman_context, last_synced_night, lifecycle, lineage_sync_of, lock_database, new_run,
        observation_rows, open_sink, publish_observations, recorded_run, replay, reset_database,
        run_position, sync, sync_record_of, sync_state_record, table_digests, trajectory_digests,
    },
    stream::{
        DIA_OBJECT_ID_OFFSET, archiving_engine_config, engine_config, storage_dir, synthetic_alerts,
    },
};
use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    seeding::SeedingContext,
    topocentric_kf::branching::{Branch, BranchCollection, RunId},
};
use fink_fat_sql::{
    SqlError, Survey,
    build::{build_archived_rows, referenced_obs_ids},
    delta, incremental,
    night_sync::{self, DeltaCounts},
    queries::branch::{FETCH_BRANCH_OBSERVATIONS_QUERY, RESOLVE_BEST_BRANCH_QUERY},
    rows::ObservationRow,
    sync_state::{self, Divergence},
};
use fink_fat_stream::{
    AlertRecord, Driver, DriverConfig, ReplaySource, StreamPaths,
    sink::{SinkFailure, SqlSink, SyncKind, SyncOutcome},
};
use photom::{NightId, observation_dataset::ObsDataset};
use postgres::{Client, error::SqlState};

/// The schema migrations, embedded here as `fink-fat-sql` embeds them, to
/// stop a database at an older version than
/// [`fink_fat_sql::schema::migrate`] brings it to.
mod embedded {
    refinery::embed_migrations!("crates/fink-fat-sql/sql/migrations");
}

/// The DDL of the trajectory tables before V3 (see the fixture's header).
const PRE_V3_TRAJECTORY_TABLES: &str = include_str!("data_sql/pre_v3_trajectory_tables.sql");

/// A driver over `alerts` (batches of `batch_size`) with the sink of
/// `database`, not started.
fn sink_driver<'a>(
    alerts: Vec<AlertRecord>,
    batch_size: usize,
    database: fink_fat_stream::DatabaseConfig,
    ctx: &'a KalmanContext,
    seeding: &'a SeedingContext,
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
        seeding,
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

/// Advance a new run through `night_ids`, publishing and syncing each night
/// through `sink`: the collection they leave.
fn sync_nights<'a>(
    sink: &mut SqlSink,
    obs_dataset: &ObsDataset,
    night_ids: &[NightId],
    config: &'a EngineConfig,
    ctx: &'a KalmanContext,
) -> BranchCollection<'a, 'a> {
    let mut collection = new_run();
    for &night_id in night_ids {
        collection = advance(collection, obs_dataset, night_id, config, ctx);
        publish_observations(sink, obs_dataset, night_id);
        sync(sink, &collection);
    }
    collection
}

/// What the failure tests start from: a new run advanced and synced night
/// after night through `sink`, up to the first night whose delta both
/// deletes branches and creates some that reference that night's
/// observations — that night advanced and its observations published, but
/// not synced.
///
/// # Returns
/// The collection one night ahead of the tables, and that night.
///
/// # Panics
/// When no night of the fixture qualifies.
fn one_night_ahead<'a>(
    sink: &mut SqlSink,
    client: &mut Client,
    obs_dataset: &ObsDataset,
    night_ids: &[NightId],
    config: &'a EngineConfig,
    ctx: &'a KalmanContext,
) -> (BranchCollection<'a, 'a>, NightId) {
    let mut collection = new_run();
    for &night_id in night_ids {
        collection = advance(collection, obs_dataset, night_id, config, ctx);
        publish_observations(sink, obs_dataset, night_id);
        let index = night_sync::read_branch_index(client).expect("read the index");
        let delta = delta::night_delta(&index, collection.published_branches());
        let tonight: HashSet<i64> = night_observations(obs_dataset, night_id)
            .iter()
            .map(|observation| *observation.id() as i64)
            .collect();
        let extends_tonight = referenced_obs_ids(&delta.created)
            .iter()
            .any(|id| tonight.contains(id));
        if !delta.removed.is_empty() && extends_tonight {
            return (collection, night_id);
        }
        sync(sink, &collection);
    }
    panic!("no fixture night both deletes branches and extends some with its observations");
}

/// Delete from `observations` one observation of `night_id` that some of
/// `branches` reference and no row of the tables does yet — an operator's
/// mistake, a partial restore. Its id.
fn delete_a_referenced_observation(
    client: &mut Client,
    branches: &[&Branch<'_, '_>],
    night_id: NightId,
) -> i64 {
    let ids = referenced_obs_ids(branches);
    client
        .query_one(
            "DELETE FROM observations WHERE id = ( \
                 SELECT min(o.id) FROM observations o \
                 WHERE o.id = ANY($1) AND o.night_id = $2 AND NOT EXISTS \
                     (SELECT 1 FROM branch_observations bo WHERE bo.obs_id = o.id)) \
             RETURNING id",
            &[&ids, &i64::from(night_id.0)],
        )
        .expect("an observation of the night a branch to write references")
        .get(0)
}

/// `result` is the failure of `branch_observations`' foreign key on
/// `observations`.
fn assert_foreign_key_violation<T: std::fmt::Debug>(result: Result<T, SqlError>) {
    match result {
        Err(SqlError::Postgres(e)) if e.code() == Some(&SqlState::FOREIGN_KEY_VIOLATION) => {}
        other => panic!("expected a foreign-key violation, got {other:?}"),
    }
}

/// `outcome` is the sink's refusal to build rows over `missing` absent
/// observations.
fn assert_missing_observations(outcome: SyncOutcome, missing: usize) {
    match outcome {
        SyncOutcome::Failed(SinkFailure::MissingObservations { missing: n }) if n == missing => {}
        other => panic!("expected {missing} missing observations, got {other:?}"),
    }
}

#[test]
fn a_replay_publishes_what_convert_would_load() {
    let _database = lock_database();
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

    let ctx = kalman_context(&config);
    let collection = final_collection(&ctx, &config);
    let last_synced = last_synced_night(&mut client);
    assert_eq!(
        last_synced,
        collection.last_closed_night_id.map(|n| i64::from(n.0))
    );
    for (table, constraint) in [
        ("branch_observations", "branch_observations_obs_id_fkey"),
        ("kf_state", "kf_state_branch_id_fkey"),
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
              'idx_branch_observations_obs_id', 'idx_observations_object_id')"
        ),
        4
    );

    // The same state loaded by `convert` must give the same tables.
    assert_identifiers_published(&observation_rows(&mut client));
    assert_tables_match_convert(&mut client, &collection, "stream");

    // `convert` records itself: a new generation, no synced night.
    let state = sync_state_record(&mut client);
    assert_eq!(state.last_synced_night, None);
    assert_eq!(state.sync_generation, stats.n_nights_synced as i64 + 1);
    assert!(!state.resync_requested);
    assert_eq!(
        state.run,
        Some(run_position(&collection)),
        "the snapshot's run"
    );
}

#[test]
fn nightly_deltas_match_full_rewrites() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "delta"));
    let ctx = kalman_context(&config);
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
        let overview_by_delta = digest(&mut client, "lineage_overview");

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
        assert_eq!(
            overview_by_delta,
            digest(&mut client, "lineage_overview"),
            "night {}: lineage_overview, delta vs full rewrite",
            night_id.0
        );
    }
    eprintln!("deltas over the fixture: {totals:?}");
    assert!(
        totals.created > 0 && totals.removed > 0,
        "the fixture must exercise inserts and deletes: {totals:?}"
    );

    let state = sync_state_record(&mut client);
    assert_eq!(state.sync_generation, 2 * night_ids.len() as i64);
    assert_eq!(
        state.last_synced_night,
        night_ids.last().map(|n| i64::from(n.0))
    );
    assert_eq!(
        count(&mut client, "SELECT n_branches FROM fink_fat_sync_state"),
        collection.published_branches().count() as i64
    );
    assert_eq!(
        count(&mut client, "SELECT n_lineages FROM fink_fat_sync_state"),
        delta::lineage_count(collection.published_branches()) as i64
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
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "repair"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    // Up to the night the first lineages start.
    let nights = &night_ids[..=NIGHTS_TO_FIRST_LINEAGES];
    let collection = sync_nights(&mut sink, &obs_dataset, nights, &config, &ctx);
    let reference = trajectory_digests(&mut client);
    let [missing, moved, ..] = collection.branches.as_slice() else {
        panic!("the fixture must leave at least two branches");
    };
    let (missing, moved) = (missing.branch_id as i64, moved.branch_id as i64);

    // Diverge: one branch gone from the 3 tables, one anchor changed, one
    // branch the engine does not have.
    let mut transaction = client.transaction().expect("transaction");
    for statement in [
        "DELETE FROM kf_state WHERE branch_id = $1",
        "DELETE FROM branch_observations WHERE branch_id = $1",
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
    let delta = delta::night_delta(&index, collection.published_branches());
    let created_ids: Vec<i64> = delta.created.iter().map(|b| b.branch_id as i64).collect();
    assert_eq!(created_ids, [missing]);
    assert_eq!(delta.removed, [moved + 1_000_000_000_000]);
    assert_eq!(delta.mutated.len(), 1);
    assert_eq!(delta.mutated[0].0, moved);

    let rows = build_rows(&mut client, &delta.created);
    let counts = night_sync::apply_night_delta(
        &mut client,
        &delta,
        &rows,
        &lineage_sync_of(&collection),
        &sync_record_of(&collection),
    )
    .expect("apply");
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

/// A night whose sync has nothing to write still records it: the night
/// advances, the generation too (readers rebuild for nothing, once), the
/// rows stay as they are.
#[test]
fn an_empty_delta_only_advances_the_record() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "empty_delta"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    // Up to the night the first lineages start, so there are rows to keep.
    let nights = &night_ids[..=NIGHTS_TO_FIRST_LINEAGES];
    let collection = sync_nights(&mut sink, &obs_dataset, nights, &config, &ctx);
    assert!(
        !collection.branches.is_empty(),
        "the fixture must leave branches"
    );
    let tables = trajectory_digests(&mut client);
    let before = sync_state_record(&mut client);

    // The same branches, one night later: what a night out of every
    // lineage's reach leaves.
    let last = collection.last_closed_night_id.expect("a closed night");
    let unchanged = BranchCollection {
        last_closed_night_id: Some(NightId(last.0 + 1)),
        ..collection.clone()
    };
    assert_eq!(
        sync(&mut sink, &unchanged),
        SyncKind::Delta(DeltaCounts::default())
    );
    assert_eq!(trajectory_digests(&mut client), tables);
    let after = sync_state_record(&mut client);
    assert_eq!(after.sync_generation, before.sync_generation + 1);
    assert_eq!(after.last_synced_night, Some(i64::from(last.0 + 1)));
    assert_eq!(after.run, before.run);
    assert_eq!(
        count(&mut client, "SELECT n_branches FROM fink_fat_sync_state"),
        collection.branches.len() as i64
    );

    // Synced: the same night again is up to date.
    assert!(matches!(
        sink.sync_night(&unchanged, &lifecycle()),
        SyncOutcome::UpToDate
    ));
}

/// `convert` of a snapshot of the run, then the stream further on in the
/// same run: `convert` records no night, so the stream's first sync is a
/// delta, and it brings the tables to the stream's state.
#[test]
fn a_converted_older_snapshot_is_caught_up_by_a_delta() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "convert_then_stream"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    // The engine runs a few nights without syncing; `convert` loads its
    // state once the first lineages exist.
    let mut older = new_run();
    for &night_id in &night_ids[..=NIGHTS_TO_FIRST_LINEAGES] {
        older = advance(older, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);
    }
    fink_fat_sql::write_bulk_tables(
        &older,
        &lifecycle(),
        &observation_rows(&mut client),
        &database_url(),
    )
    .expect("convert");
    let converted = sync_state_record(&mut client);
    assert_eq!(converted.last_synced_night, None);
    assert_eq!(converted.run, Some(run_position(&older)));

    assert!(
        !older.branches.is_empty(),
        "the converted state must hold branches"
    );

    // Then up to the window's 11th night, where branches extended, pruned or
    // merged since the convert replace some of its own: the delta creates
    // and removes.
    let mut newer = older.clone();
    for &night_id in &night_ids[NIGHTS_TO_FIRST_LINEAGES + 1..11] {
        newer = advance(newer, &obs_dataset, night_id, &config, &ctx);
        publish_observations(&mut sink, &obs_dataset, night_id);
    }
    let SyncKind::Delta(counts) = sync(&mut sink, &newer) else {
        panic!("after a convert of the same run, the stream syncs by delta");
    };
    assert!(counts.created > 0 && counts.removed > 0, "{counts:?}");
    let synced = sync_state_record(&mut client);
    assert_eq!(
        synced.last_synced_night,
        newer.last_closed_night_id.map(|n| i64::from(n.0))
    );
    assert_eq!(synced.run, Some(run_position(&newer)));

    // The tables are those a full rewrite of the stream's state gives.
    let by_delta = trajectory_digests(&mut client);
    sync_state::request_full_resync(&mut client).expect("request a full rewrite");
    assert_eq!(sync(&mut sink, &newer), SyncKind::Full);
    assert_eq!(trajectory_digests(&mut client), by_delta);
}

/// `fink-fat db resync` only records the request; the stream rewrites the
/// tables at its next start-up, even with nothing new to track, and only
/// once.
#[test]
fn db_resync_rewrites_the_tables_at_the_next_start_up() {
    let _database = lock_database();
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "resync"));
    let mut client = connect();
    reset_database(&mut client);

    replay(alerts, database(&database_url()), &config);
    let published = table_digests(&mut client);
    let before = sync_state_record(&mut client);

    fink_fat_db(&["resync"]);
    let requested = sync_state_record(&mut client);
    assert!(requested.resync_requested);
    assert_eq!(
        requested.sync_generation, before.sync_generation,
        "a request is not a write"
    );

    // Up to date, yet rewritten: the request comes first.
    let restarted = replay(Vec::new(), database(&database_url()), &config);
    assert_eq!(restarted.n_nights_synced, 1);
    assert_eq!(restarted.n_sync_failures, 0);
    let rewritten = sync_state_record(&mut client);
    assert!(
        !rewritten.resync_requested,
        "the rewrite clears its request"
    );
    assert_eq!(rewritten.sync_generation, before.sync_generation + 1);
    assert_eq!(rewritten.last_synced_night, before.last_synced_night);
    assert_eq!(table_digests(&mut client), published);

    let again = replay(Vec::new(), database(&database_url()), &config);
    assert_eq!(again.n_nights_synced, 0, "done once");
}

#[test]
fn a_failed_delta_leaves_the_tables_and_the_record_untouched() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "failed_delta"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);
    let (collection, night_id) = one_night_ahead(
        &mut sink,
        &mut client,
        &obs_dataset,
        &night_ids,
        &config,
        &ctx,
    );

    // The night's delta, its rows built while every observation is there.
    let index = night_sync::read_branch_index(&mut client).expect("read the index");
    let delta = delta::night_delta(&index, collection.published_branches());
    let rows = build_rows(&mut client, &delta.created);
    delete_a_referenced_observation(&mut client, &delta.created, night_id);
    let tables = trajectory_digests(&mut client);
    let state = sync_state_record(&mut client);

    // The sink checks the observations before writing anything.
    assert_missing_observations(sink.sync_night(&collection, &lifecycle()), 1);
    assert_eq!(trajectory_digests(&mut client), tables);
    assert_eq!(sync_state_record(&mut client), state);

    // Past that check, the foreign key fails in the middle of the
    // transaction, after the deletes: all of it is rolled back.
    assert_foreign_key_violation(night_sync::apply_night_delta(
        &mut client,
        &delta,
        &rows,
        &lineage_sync_of(&collection),
        &sync_record_of(&collection),
    ));
    assert_eq!(
        trajectory_digests(&mut client),
        tables,
        "the removed branches are back"
    );
    assert_eq!(sync_state_record(&mut client), state, "nothing recorded");

    // With the observation back, the next sync applies the same delta.
    publish_observations(&mut sink, &obs_dataset, night_id);
    assert_eq!(
        sync(&mut sink, &collection),
        SyncKind::Delta(DeltaCounts::from(&delta))
    );
    assert_eq!(last_synced_night(&mut client), Some(i64::from(night_id.0)));
}

#[test]
fn a_failed_rewrite_keeps_the_resync_request() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "failed_rewrite"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);
    let (collection, night_id) = one_night_ahead(
        &mut sink,
        &mut client,
        &obs_dataset,
        &night_ids,
        &config,
        &ctx,
    );

    sync_state::request_full_resync(&mut client).expect("request a full rewrite");
    let branches: Vec<&Branch> = collection.branches.iter().collect();
    let rows = build_rows(&mut client, &branches);
    delete_a_referenced_observation(&mut client, &branches, night_id);
    let tables = trajectory_digests(&mut client);
    let state = sync_state_record(&mut client);
    assert!(state.resync_requested);

    assert_missing_observations(sink.sync_night(&collection, &lifecycle()), 1);
    assert_foreign_key_violation(night_sync::rewrite_trajectory_tables(
        &mut client,
        &rows,
        &lineage_sync_of(&collection),
        &sync_record_of(&collection),
    ));
    assert_eq!(
        trajectory_digests(&mut client),
        tables,
        "every deleted row is back"
    );
    assert_eq!(
        sync_state_record(&mut client),
        state,
        "the rewrite stays requested"
    );

    // With the observation back, the next sync is the requested rewrite.
    publish_observations(&mut sink, &obs_dataset, night_id);
    assert_eq!(sync(&mut sink, &collection), SyncKind::Full);
    assert!(!sync_state_record(&mut client).resync_requested);
}

/// `(rows of orbit_fit_failures, SkyBoT checks still linked to a branch)`.
fn explorer_history(client: &mut Client) -> (i64, i64) {
    (
        count(client, "SELECT count(*) FROM orbit_fit_failures"),
        count(
            client,
            "SELECT count(*) FROM skybot_obs_status WHERE branch_id IS NOT NULL",
        ),
    )
}

#[test]
fn a_failed_reset_keeps_the_explorer_history_linked() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "failed_reset"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);
    let (collection, night_id) = one_night_ahead(
        &mut sink,
        &mut client,
        &obs_dataset,
        &night_ids,
        &config,
        &ctx,
    );
    let linked = some_branch_observation(&mut client);
    record_explorer_history(&mut client, &linked);

    // Another run, allowed to take the tables over.
    let other_run = BranchCollection {
        run_id: Some(RunId(collection.run_id.expect("a run").0 ^ 1)),
        ..collection.clone()
    };
    sync_state::request_reset(&mut client).expect("request a reset");
    let branches: Vec<&Branch> = other_run.branches.iter().collect();
    let rows = build_rows(&mut client, &branches);
    delete_a_referenced_observation(&mut client, &branches, night_id);
    let tables = table_digests(&mut client);
    let state = sync_state_record(&mut client);
    let history = explorer_history(&mut client);
    assert_eq!(history, (1, 1));

    assert_missing_observations(sink.sync_night(&other_run, &lifecycle()), 1);
    assert_foreign_key_violation(night_sync::reset_to_run(
        &mut client,
        &rows,
        &[],
        &lineage_sync_of(&other_run),
        &sync_record_of(&other_run),
    ));
    assert_eq!(
        table_digests(&mut client),
        tables,
        "the engine tables and the archive are back"
    );
    assert_eq!(
        explorer_history(&mut client),
        history,
        "the history stays linked to the run it was made for"
    );
    assert_eq!(
        sync_state_record(&mut client),
        state,
        "the reset stays requested"
    );

    // With the observation back, the next sync is the requested reset.
    publish_observations(&mut sink, &obs_dataset, night_id);
    assert_eq!(sync(&mut sink, &other_run), SyncKind::Reset);
    assert_eq!(explorer_history(&mut client), (0, 0));
    assert_eq!(recorded_run(&mut client), Some(run_position(&other_run)));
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
    let _database = lock_database();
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

    // The same alerts, the storage started again from scratch: this run
    // hands out ids from the same counters, the very ones the tables use
    // (for other branches) — only its run id tells it from the first.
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

    let ctx = kalman_context(&second_config);
    let collection = final_collection(&ctx, &second_config);
    let second_run = run_position(&collection);
    assert_ne!(second_run.run_id, first_run.run_id);
    let state = sync_state_record(&mut client);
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
    assert_tables_match_convert(&mut client, &collection, "reset");
}

#[test]
fn an_older_snapshot_of_the_run_is_refused() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = engine_config(&storage_dir(&tmp, "older"));
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);

    let [first, second, ..] = night_ids.as_slice() else {
        panic!("the fixture must have two nights");
    };
    let older = sync_nights(&mut sink, &obs_dataset, &[*first], &config, &ctx);
    let newer = advance(older.clone(), &obs_dataset, *second, &config, &ctx);
    publish_observations(&mut sink, &obs_dataset, *second);
    sync(&mut sink, &newer);
    let published = trajectory_digests(&mut client);

    // The older state of the same run: refused, nothing written.
    match sink.sync_night(&older, &lifecycle()) {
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
    match sink.sync_night(&other_run, &lifecycle()) {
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
    let _database = lock_database();
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "outage"));
    let mut client = connect();
    reset_database(&mut client);

    let down = replay(alerts.clone(), database(UNREACHABLE_DATABASE_URL), &config);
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

    let ctx = kalman_context(&config);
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

/// Bring the emptied test database to schema `version` exactly.
fn migrate_to(client: &mut Client, version: i32) {
    embedded::migrations::runner()
        .set_target(refinery::Target::Version(version))
        .run(client)
        .expect("migrate to an older version");
}

/// `archived_trajectories` without the `kalman_gain` column V7 drops, as a
/// subquery [`digest`] accepts: the digest of rows written before V7 then
/// matches that of the same rows after it.
fn archived_trajectories_without_kalman_gain(client: &mut Client) -> String {
    let columns: Vec<String> = client
        .query(
            "SELECT quote_ident(column_name::text) FROM information_schema.columns \
             WHERE table_schema = 'public' AND table_name = 'archived_trajectories' \
               AND column_name <> 'kalman_gain' \
             ORDER BY ordinal_position",
            &[],
        )
        .expect("columns of archived_trajectories")
        .iter()
        .map(|row| row.get(0))
        .collect();
    format!("(SELECT {} FROM archived_trajectories)", columns.join(", "))
}

/// One branch as a V6 database held it: its bank summary, two hypotheses
/// and their states. The second hypothesis has the larger `log_weight`.
const V6_BRANCH_WITH_TWO_HYPOTHESES: &str = "\
    INSERT INTO branches (branch_id, lineage_id, parent_branch_id, \
        ancestor_at_scan_horizon, ancestor_creation_step, last_real_update_step, \
        n_real_updates, cumulative_llr, lineage_designation, designation, \
        arc_length_days, n_nights, median_inter_night_dt_days, n_observations, \
        well_sampled_nights) \
    VALUES (1, 1, 0, 0, 0, 0, 3, 0.0, 'L1', 'B1', 2.0, 2, 2.0, 4, 2); \
    INSERT INTO kf_bank (branch_id, n_steps, absolute_magnitude_estimate, \
        absolute_magnitude_sample_count) VALUES (1, 3, 15.5, 2); \
    INSERT INTO hypotheses (hypothesis_id, branch_id, local_hyp_id, log_weight, \
        recent_log_liks) VALUES (10, 1, 0, -2.0, '{}'), (11, 1, 1, -0.5, '{}'); \
    INSERT INTO kf_state (hypothesis_id, ra, dec, ra_dot, dec_dot, rho, rho_dot, \
        covariance, epoch, r_obs_x, r_obs_y, r_obs_z, v_obs_x, v_obs_y, v_obs_z, \
        universal_anomaly, kalman_gain, nis_ema, dynamic_family, semi_major_axis, \
        eccentricity) \
    VALUES (10, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0, '{1, 0}', 60000.0, 1.0, 0.0, 0.0, \
            0.0, 0.017, 0.0, NULL, NULL, NULL, 'Unknown', 0.0, 0.0), \
           (11, 0.2, 0.0, 0.0, 0.0, 2.0, 0.0, '{1, 0}', 60000.0, 1.0, 0.0, 0.0, \
            0.0, 0.017, 0.0, NULL, '{0}', 1.0, 'MB>Inner', 2.5, 0.1);";

/// V7 keeps, for each branch, the state of its best hypothesis (largest
/// `log_weight`) with its bank summary, and drops the bank tables and the
/// Kalman gain.
#[test]
fn v7_keeps_the_best_hypothesis_of_each_branch() {
    let _database = lock_database();
    let mut client = connect();
    reset_database(&mut client);
    migrate_to(&mut client, 6);
    client
        .batch_execute(V6_BRANCH_WITH_TWO_HYPOTHESES)
        .expect("a V6 branch with two hypotheses");

    fink_fat_sql::schema::migrate(&mut client).expect("migrate to the latest version");

    let rows = client
        .query(
            "SELECT branch_id, n_steps, absolute_magnitude_estimate, \
                    absolute_magnitude_sample_count, ra, rho, nis_ema, dynamic_family \
             FROM kf_state",
            &[],
        )
        .expect("kf_state");
    assert_eq!(rows.len(), 1, "one state per branch");
    let row = &rows[0];
    assert_eq!(row.get::<_, i64>(0), 1);
    assert_eq!(row.get::<_, i64>(1), 3, "n_steps from kf_bank");
    assert_eq!(row.get::<_, Option<f64>>(2), Some(15.5));
    assert_eq!(row.get::<_, i32>(3), 2);
    assert_eq!(
        row.get::<_, f64>(4),
        0.2,
        "the state of the larger log_weight"
    );
    assert_eq!(row.get::<_, f64>(5), 2.0);
    assert_eq!(row.get::<_, Option<f64>>(6), Some(1.0));
    assert_eq!(row.get::<_, String>(7), "MB>Inner");

    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM pg_class WHERE relname IN \
             ('hypotheses', 'kf_bank', 'branch_best_state', 'kf_state_v6')"
        ),
        0,
        "the bank tables are gone"
    );
    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM information_schema.columns \
             WHERE table_schema = 'public' AND column_name = 'kalman_gain'"
        ),
        0,
        "no table keeps the Kalman gain"
    );
}

/// Create the trajectory tables as fink-fat did before V3, in `public` and
/// in the former swap's staging schema, each with one branch referencing
/// observation `obs_id` — the leftovers V3 replaces.
fn create_pre_v3_trajectory_tables(client: &mut Client, obs_id: i64) {
    const ONE_BRANCH: &str = "\
        INSERT INTO branches (branch_id, lineage_id, parent_branch_id, \
            ancestor_at_scan_horizon, ancestor_creation_step, last_real_update_step, \
            n_real_updates, cumulative_llr, lineage_designation, designation, \
            arc_length_days, n_nights, median_inter_night_dt_days, n_observations, \
            well_sampled_nights) \
        VALUES (1, 1, 0, 0, 0, 0, 1, 0.0, 'L1', 'B1', 0.0, 1, NULL, 1, 0); \
        INSERT INTO kf_bank (branch_id, n_steps, absolute_magnitude_estimate, \
            absolute_magnitude_sample_count) VALUES (1, 1, NULL, 0);";
    for search_path in ["public", "fink_fat_staging, public"] {
        let mut transaction = client.transaction().expect("transaction");
        transaction
            .batch_execute(&format!(
                "CREATE SCHEMA IF NOT EXISTS fink_fat_staging; \
                 SET LOCAL search_path = {search_path}; \
                 {PRE_V3_TRAJECTORY_TABLES} {ONE_BRANCH}"
            ))
            .expect("the pre-V3 trajectory tables");
        transaction
            .execute(
                "INSERT INTO branch_observations (branch_id, position, obs_id) VALUES (1, 0, $1)",
                &[&obs_id],
            )
            .expect("a branch observation");
        transaction.commit().expect("commit");
    }
}

/// A database as fink-fat left it at schema V2 — the trajectory tables of
/// its nightly swap, a staging schema, observations, archived trajectories
/// and a sync record — is upgraded by the stream's start-up, and its first
/// sync fills the new tables: a delta inserting every branch, the kept
/// archive rows not duplicated.
#[test]
fn the_v3_migration_upgrades_a_v2_database_with_data() {
    let _database = lock_database();
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    // Archiving: the kept archive rows are part of what is upgraded.
    let config = archiving_engine_config(&storage_dir(&tmp, "upgrade"));
    let ctx = kalman_context(&config);
    let mut client = connect();

    // The data a V2 deployment would hold: the rows a run publishes.
    reset_database(&mut client);
    replay(alerts, database(&database_url()), &config);
    let observations = observation_rows(&mut client);
    let collection = final_collection(&ctx, &config);
    let archived = build_archived_rows(&collection.archived);
    assert!(!archived.is_empty(), "the fixture archives trajectories");

    // The same data in a V2 database.
    reset_database(&mut client);
    migrate_to(&mut client, 2);
    let mut transaction = client.transaction().expect("transaction");
    incremental::insert_observations(&mut transaction, &observations).expect("observations");
    incremental::insert_archived(&mut transaction, &archived).expect("archived trajectories");
    transaction
        .execute(
            "INSERT INTO fink_fat_sync_state (last_synced_night) VALUES ($1)",
            &[&collection.last_closed_night_id.map(|n| i64::from(n.0))],
        )
        .expect("a V2 sync record");
    transaction.commit().expect("commit");
    create_pre_v3_trajectory_tables(&mut client, observations[0].id);
    let archived_before = archived_trajectories_without_kalman_gain(&mut client);
    let kept = [
        digest(&mut client, "observations"),
        digest(&mut client, &archived_before),
    ];

    // The stream restarts on the upgraded binary: migration, then a sync.
    let restarted = replay(Vec::new(), database(&database_url()), &config);
    assert_eq!(restarted.n_nights_synced, 1);
    assert_eq!(restarted.n_sync_failures, 0);

    let latest = embedded::migrations::runner()
        .get_migrations()
        .iter()
        .map(|migration| i64::from(migration.version()))
        .max();
    assert_eq!(
        Some(count(
            &mut client,
            "SELECT max(version)::bigint FROM refinery_schema_history"
        )),
        latest,
        "the restart applies every later migration"
    );
    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM pg_namespace \
             WHERE nspname IN ('fink_fat_staging', 'fink_fat_retired')"
        ),
        0,
        "the swap's schemas are gone"
    );
    assert_eq!(
        [
            digest(&mut client, "observations"),
            digest(&mut client, "archived_trajectories"),
        ],
        kept,
        "observations and archives survive the migration, not duplicated"
    );
    for table in ["archived_trajectories", "fink_fat_sync_state", "branches"] {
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
    let state = sync_state_record(&mut client);
    assert_eq!(state.run, Some(run_position(&collection)), "run adopted");
    assert_eq!(state.sync_generation, 1, "one write since the migration");
    assert_tables_match_convert(&mut client, &collection, "upgraded stream");
}

#[test]
fn incremental_inserts_are_idempotent() {
    let _database = lock_database();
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

#[test]
fn db_status_and_migrate_report_the_schema() {
    let _database = lock_database();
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
    let _database = lock_database();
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
    let _database = lock_database();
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
    let ctx = kalman_context(&config);
    let seeding = seeding_context(&config);
    let mut first = sink_driver(
        alerts.clone(),
        1,
        database(&database_url()),
        &ctx,
        &seeding,
        &config,
    );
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
    sink_driver(
        alerts,
        1,
        database(&database_url()),
        &ctx,
        &seeding,
        &config,
    )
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
    let _database = lock_database();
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
    let _database = lock_database();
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
    let _database = lock_database();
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
