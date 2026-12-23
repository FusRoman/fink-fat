//! Lineage lifecycle end to end: protected lineages go to the trash instead
//! of disappearing, admin commands take them out (delete or reactivate), and
//! the database mirrors both (`lineage_status`, `lineage_admin_commands`).
//!
//! The engine runs on the `tests/data` fixture with an **aggressive**
//! configuration (see [`aggressive_config`]): every lineage is stale after
//! [`STALE_AFTER_NIGHTS`] nights without a real update, whatever its score,
//! and every extended lineage is protected — so the 20 fixture nights fill
//! the trash.
//!
//! The first two tests need no database. The others **require a running
//! Postgres** and drop the fink-fat tables of the database they point at,
//! like `stream_sql.rs` (see `common::sql`).

mod common;

use std::collections::{HashMap, HashSet};

use common::{
    database_url, load_fixture, load_nights, night_observations, seeding_context,
    sql::{
        TRAJECTORY_TABLES, advance, assert_tables_match_convert_with, connect, count, database,
        digest, final_collection, kalman_context, lock_database, new_run, open_sink,
        publish_observations, replay, reset_database, trajectory_digests,
    },
    stream::{engine_config, storage_dir, synthetic_alerts},
};
use fink_fat_engine::{
    engine_config::{
        EngineConfig, kalman_context::KalmanContext, lifecycle_config::LifecycleConfig,
    },
    sky_index::healpix_binner::HealpixBinner,
    tracking::{
        AdminAction, AdminCommand, AppliedCommand, ArchivedTrajectory, BranchCollection, BranchId,
        CommandOutcome, LifecycleMark, LineageClass, NightSession, SiteEphemeris, VisitSettings,
        lifecycle::classify_branch, visit::group_observations_into_visits,
    },
};
use fink_fat_io::snapshot;
use fink_fat_sql::{lifecycle, sync_state};
use fink_fat_stream::sink::{SqlSink, SyncKind, SyncOutcome};
use photom::{NightId, observation_dataset::ObsDataset};
use postgres::Client;
use tempfile::TempDir;

/// Nights without a real update after which every lineage is stale in the
/// [`aggressive_config`].
const STALE_AFTER_NIGHTS: usize = 3;

/// A designation no lineage has.
const UNKNOWN_DESIGNATION: &str = "FF0000NOSUCHLINEAGE";

/// The test configuration, made to fill the trash within the fixture: a
/// lineage is stale after [`STALE_AFTER_NIGHTS`] nights whatever its score
/// (an LLR floor above any score), and protected as soon as it was extended
/// on a second night.
fn aggressive_config(tmp: &TempDir, name: &str) -> EngineConfig {
    let mut config = engine_config(&storage_dir(tmp, name));
    config.advance_params.max_lineage_lifetime_nights = STALE_AFTER_NIGHTS;
    config.advance_params.stale_llr_floor = 1e12;
    config.lifecycle = LifecycleConfig {
        protected_min_real_updates: 2,
        protected_min_nights: 2,
    };
    config
}

/// Advance `collection` by `night_id` as `BranchCollection::advance_one_night`
/// does, applying `commands` right after the night opens, as the streaming
/// driver does.
///
/// # Returns
/// The closed collection and the commands applied.
fn advance_with_commands<'a>(
    collection: BranchCollection,
    obs_dataset: &ObsDataset,
    night_id: NightId,
    config: &'a EngineConfig,
    ctx: &'a KalmanContext,
    commands: &[AdminCommand],
) -> (BranchCollection, Vec<AppliedCommand>) {
    let night_obs = night_observations(obs_dataset, night_id);
    let params = &config.advance_params;
    let binner = HealpixBinner::new(config.healpix_depth);
    let seeding = seeding_context(config);
    let step = collection.current_step;
    let mut session =
        NightSession::begin(collection, Some(night_id), step).expect("open the fixture night");
    let applied = session.apply_admin_commands(commands);
    for visit in group_observations_into_visits(&night_obs, params.visit_epoch_tolerance_days) {
        session.advance_visit(
            &visit,
            &SiteEphemeris::new(obs_dataset, ctx),
            VisitSettings::new(ctx, config),
            &binner,
        );
    }
    let closed = session
        .close(&night_obs, ctx, &seeding, config)
        .expect("close the fixture night");
    (closed, applied)
}

/// A command with a given id.
fn command(id: i64, designation: &str, action: AdminAction) -> AdminCommand {
    AdminCommand {
        id,
        lineage_designation: BranchId(designation.to_string()),
        action,
    }
}

/// Class of each live lineage (the highest of its branches), by designation.
fn live_classes(
    collection: &BranchCollection,
    config: &LifecycleConfig,
) -> HashMap<String, LineageClass> {
    let mut classes: HashMap<String, LineageClass> = HashMap::new();
    for branch in &collection.branches {
        let class = classify_branch(branch, config);
        classes
            .entry(branch.lineage_designation.to_string())
            .and_modify(|known| *known = (*known).max(class))
            .or_insert(class);
    }
    classes
}

/// Designations of the trashed lineages.
fn trashed_designations(collection: &BranchCollection) -> HashSet<String> {
    collection
        .trashed
        .iter()
        .map(|trashed| trashed.lineage_designation().to_string())
        .collect()
}

/// The lineage an archived trajectory came from: its designation is
/// `{lineage designation}-{suffix}`.
fn archived_lineage(archived: &ArchivedTrajectory) -> &str {
    archived
        .designation
        .as_str()
        .split_once('-')
        .map_or(archived.designation.as_str(), |(lineage, _)| lineage)
}

/// Advance `collection` through `nights` until its trash holds at least
/// `n_trashed` lineages.
///
/// # Panics
/// When `nights` runs out first.
fn advance_until_trashed<'a>(
    mut collection: BranchCollection,
    nights: &mut impl Iterator<Item = NightId>,
    n_trashed: usize,
    obs_dataset: &ObsDataset,
    config: &'a EngineConfig,
    ctx: &'a KalmanContext,
) -> BranchCollection {
    for night_id in nights.by_ref() {
        collection = advance(collection, obs_dataset, night_id, config, ctx);
        if collection.trashed.len() >= n_trashed {
            return collection;
        }
    }
    panic!(
        "the fixture never put {n_trashed} lineages in the trash (got {})",
        collection.trashed.len()
    );
}

#[test]
fn a_protected_lineage_never_disappears_without_a_command() {
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = aggressive_config(&tmp, "invariant");
    let ctx = kalman_context(&config);

    let mut collection = new_run();
    let mut protected_before: HashSet<String> = HashSet::new();
    let mut ever_trashed: HashSet<String> = HashSet::new();
    for &night_id in &night_ids {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        let classes = live_classes(&collection, &config.lifecycle);
        let trashed = trashed_designations(&collection);

        for designation in &protected_before {
            assert!(
                classes.contains_key(designation) || trashed.contains(designation),
                "night {}: protected lineage {designation} is neither tracked nor trashed",
                night_id.0
            );
        }
        for archived in &collection.archived {
            assert!(
                !protected_before.contains(archived_lineage(archived)),
                "night {}: protected lineage {} was archived without a command",
                night_id.0,
                archived.designation
            );
        }
        for trashed in &collection.trashed {
            assert_eq!(
                classify_branch(&trashed.branch, &config.lifecycle),
                LineageClass::Protected,
                "night {}: only protected branches go to the trash",
                night_id.0
            );
        }

        ever_trashed.extend(trashed.iter().cloned());
        protected_before = classes
            .into_iter()
            .filter(|(_, class)| *class == LineageClass::Protected)
            .map(|(designation, _)| designation)
            .chain(trashed)
            .collect();
    }
    eprintln!("lineages trashed over the fixture: {}", ever_trashed.len());
    assert!(
        !ever_trashed.is_empty(),
        "the aggressive configuration must fill the trash"
    );
}

#[test]
fn admin_commands_take_lineages_out_of_the_trash() {
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = aggressive_config(&tmp, "commands");
    let ctx = kalman_context(&config);
    let mut nights = night_ids.iter().copied();

    let collection = advance_until_trashed(new_run(), &mut nights, 2, &obs_dataset, &config, &ctx);
    let reactivated = collection.trashed[0].lineage_designation().to_string();
    let deleted = collection.trashed[1].lineage_designation().to_string();
    assert_ne!(reactivated, deleted);
    let n_trashed = collection.trashed.len();
    let step = collection.current_step;
    let night_id = nights.next().expect("a night after the trash filled");

    let commands = [
        command(1, &reactivated, AdminAction::Reactivate),
        command(2, &deleted, AdminAction::Delete),
        command(3, UNKNOWN_DESIGNATION, AdminAction::Delete),
        command(4, &reactivated, AdminAction::Delete),
    ];
    let (collection, applied) =
        advance_with_commands(collection, &obs_dataset, night_id, &config, &ctx, &commands);

    let outcomes: Vec<(i64, CommandOutcome)> =
        applied.iter().map(|a| (a.command_id, a.outcome)).collect();
    assert_eq!(
        outcomes,
        [
            (1, CommandOutcome::Reactivated),
            (2, CommandOutcome::Deleted),
            (3, CommandOutcome::NotInTrash),
            (4, CommandOutcome::NotInTrash),
        ]
    );
    let now = LifecycleMark::new(step, Some(night_id));
    assert!(applied.iter().all(|a| a.applied_at == now));
    assert_eq!(collection.pending_command_outcomes, applied);

    // The deleted lineage left the trash for the archive.
    let trashed = trashed_designations(&collection);
    assert!(!trashed.contains(&deleted));
    assert!(
        collection
            .archived
            .iter()
            .any(|archived| archived_lineage(archived) == deleted),
        "the deleted lineage is archived"
    );

    // The reactivated lineage is tracked again, from age zero: it cannot
    // be stale the night it came back.
    assert!(!trashed.contains(&reactivated));
    let live: Vec<_> = collection
        .branches
        .iter()
        .filter(|branch| branch.lineage_designation.as_str() == reactivated)
        .collect();
    assert!(!live.is_empty(), "the reactivated lineage is live");
    assert!(live.iter().all(|branch| branch.reactivated_at == Some(now)));
    assert!(
        collection.trashed.len() >= n_trashed - 2,
        "only the two commanded lineages left the trash"
    );

    // The trash, the pending outcomes and the new branch fields survive the
    // snapshot.
    let snapshot_path = storage_dir(&tmp, "commands").join("round_trip.rkyv");
    snapshot::save(&snapshot_path, &collection).expect("save the snapshot");
    let loaded = snapshot::load(&snapshot_path).expect("load the snapshot");
    assert_eq!(
        loaded.pending_command_outcomes,
        collection.pending_command_outcomes
    );
    let marks = |c: &BranchCollection| -> Vec<(String, LifecycleMark, u64)> {
        c.trashed
            .iter()
            .map(|t| {
                (
                    t.lineage_designation().to_string(),
                    t.trashed_at,
                    t.branch.branch_id,
                )
            })
            .collect()
    };
    assert_eq!(marks(&loaded), marks(&collection));
    let fields = |c: &BranchCollection| -> Vec<(u64, usize, Option<LifecycleMark>)> {
        c.published_branches()
            .map(|b| (b.branch_id, b.n_nights, b.reactivated_at))
            .collect()
    };
    assert_eq!(fields(&loaded), fields(&collection));

    // If it goes stale again, it is trashed again, its age counted from the
    // reactivation.
    let mut collection = loaded;
    for night_id in nights {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        if let Some(trashed) = collection
            .trashed
            .iter()
            .find(|t| t.lineage_designation().as_str() == reactivated)
        {
            assert!(
                trashed.trashed_at.step >= step + STALE_AFTER_NIGHTS,
                "re-trashed at step {} after a reactivation at step {step}",
                trashed.trashed_at.step
            );
            assert_eq!(trashed.branch.reactivated_at, Some(now));
            break;
        }
    }
}

/// Digests of the 3 trajectory tables, `lineage_status` and
/// `lineage_overview`.
fn published_digests(client: &mut Client) -> Vec<(i64, String)> {
    let mut digests = trajectory_digests(client);
    digests.push(digest(client, "lineage_status"));
    digests.push(digest(client, "lineage_overview"));
    digests
}

/// Queue the collection's fresh archive (kept in `archive` for a later
/// `convert`), publish the night's observations, and sync.
fn publish_night(
    sink: &mut SqlSink,
    collection: &mut BranchCollection,
    archive: &mut Vec<ArchivedTrajectory>,
    obs_dataset: &ObsDataset,
    night_id: NightId,
    config: &LifecycleConfig,
) -> SyncOutcome {
    let fresh = std::mem::take(&mut collection.archived);
    archive.extend(fresh.iter().cloned());
    sink.queue_archived(fresh).expect("queue the archive");
    publish_observations(sink, obs_dataset, night_id);
    sink.sync_night(collection, config)
}

/// The `lineage_status` row of `designation`: `(status, class,
/// trashed_at_night, reactivated, reactivated_at_night)`.
type StatusRow = (String, String, Option<i64>, bool, Option<i64>);

/// The `lineage_status` row of `designation`, if any.
fn status_of(client: &mut Client, designation: &str) -> Option<StatusRow> {
    client
        .query_opt(
            "SELECT status, class, trashed_at_night, reactivated, reactivated_at_night \
             FROM lineage_status WHERE lineage_designation = $1",
            &[&designation],
        )
        .expect("read lineage_status")
        .map(|row| (row.get(0), row.get(1), row.get(2), row.get(3), row.get(4)))
}

/// `(id, outcome, applied_at_night)` of every admin command, by id.
fn command_rows(client: &mut Client) -> Vec<(i64, Option<String>, Option<i64>)> {
    client
        .query(
            "SELECT id, outcome, applied_at_night FROM lineage_admin_commands ORDER BY id",
            &[],
        )
        .expect("read lineage_admin_commands")
        .iter()
        .map(|row| (row.get(0), row.get(1), row.get(2)))
        .collect()
}

#[test]
fn the_trash_is_published_and_each_command_recorded_once() {
    let _database = lock_database();
    let (tmp, obs_dataset, night_ids) = load_fixture();
    let config = aggressive_config(&tmp, "sql");
    let ctx = kalman_context(&config);
    let mut client = connect();
    reset_database(&mut client);
    let mut sink = open_sink(&config);
    let mut archive = Vec::new();
    let mut nights = night_ids.iter().copied();

    // Night after night until two lineages are trashed: the trash is
    // published, and a delta writes what a full rewrite would.
    let mut collection = new_run();
    for night_id in nights.by_ref() {
        collection = advance(collection, &obs_dataset, night_id, &config, &ctx);
        let synced = publish_night(
            &mut sink,
            &mut collection,
            &mut archive,
            &obs_dataset,
            night_id,
            &config.lifecycle,
        );
        assert!(
            matches!(
                synced,
                SyncOutcome::Synced {
                    kind: SyncKind::Delta(_),
                    ..
                }
            ),
            "{synced:?}"
        );
        let by_delta = published_digests(&mut client);
        sync_state::request_full_resync(&mut client).expect("request a full rewrite");
        assert!(matches!(
            sink.sync_night(&collection, &config.lifecycle),
            SyncOutcome::Synced {
                kind: SyncKind::Full,
                ..
            }
        ));
        let by_rewrite = published_digests(&mut client);
        let tables = TRAJECTORY_TABLES
            .iter()
            .chain(&["lineage_status", "lineage_overview"]);
        for ((table, by_delta), by_rewrite) in tables.zip(&by_delta).zip(&by_rewrite) {
            assert_eq!(
                by_delta, by_rewrite,
                "night {}: table {table}, delta vs full rewrite",
                night_id.0
            );
        }

        for trashed in &collection.trashed {
            let designation = trashed.lineage_designation().as_str();
            let (status, class, trashed_at_night, ..) =
                status_of(&mut client, designation).expect("a trashed lineage has a status row");
            assert_eq!((status.as_str(), class.as_str()), ("trashed", "protected"));
            assert_eq!(trashed_at_night, trashed.trashed_at.night_id.map(i64::from));
            let n_rows = client
                .query_one(
                    "SELECT count(*) FROM branches WHERE branch_id = $1",
                    &[&(trashed.branch.branch_id as i64)],
                )
                .expect("count branches")
                .get::<_, i64>(0);
            assert_eq!(
                n_rows, 1,
                "a trashed lineage stays in the trajectory tables"
            );
        }
        if collection.trashed.len() >= 2 {
            break;
        }
    }
    assert!(
        collection.trashed.len() >= 2,
        "the fixture must fill the trash"
    );
    let reactivated = collection.trashed[0].lineage_designation().to_string();
    let deleted = collection.trashed[1].lineage_designation().to_string();

    // An admin queues three commands.
    client
        .execute(
            "INSERT INTO lineage_admin_commands (lineage_designation, action) \
             VALUES ($1, 'reactivate'), ($2, 'delete'), ($3, 'delete')",
            &[&reactivated, &deleted, &UNKNOWN_DESIGNATION],
        )
        .expect("queue the commands");
    let fetched = sink.fetch_admin_commands().expect("read the commands");
    let queued: Vec<(&str, AdminAction)> = fetched
        .iter()
        .map(|c| (c.lineage_designation.as_str(), c.action))
        .collect();
    assert_eq!(
        queued,
        [
            (reactivated.as_str(), AdminAction::Reactivate),
            (deleted.as_str(), AdminAction::Delete),
            (UNKNOWN_DESIGNATION, AdminAction::Delete),
        ]
    );

    // Night A applies them; its sync never commits (a crash, or Postgres
    // down): the commands stay pending in the database.
    let night_a = nights.next().expect("night A");
    let (mut collection, applied) =
        advance_with_commands(collection, &obs_dataset, night_a, &config, &ctx, &fetched);
    assert_eq!(applied.len(), 3);
    assert_eq!(
        count(
            &mut client,
            "SELECT count(*) FROM lineage_admin_commands WHERE outcome IS NULL"
        ),
        3
    );

    // Night B reads them again: the engine knows they were applied.
    let night_b = nights.next().expect("night B");
    let fetched_again = sink
        .fetch_admin_commands()
        .expect("read the commands again");
    assert_eq!(fetched_again, fetched);
    let archived_a = std::mem::take(&mut collection.archived);
    archive.extend(archived_a.iter().cloned());
    sink.queue_archived(archived_a)
        .expect("queue night A's archive");
    publish_observations(&mut sink, &obs_dataset, night_a);
    let (mut collection, applied_again) = advance_with_commands(
        collection,
        &obs_dataset,
        night_b,
        &config,
        &ctx,
        &fetched_again,
    );
    assert!(applied_again.is_empty(), "no command is applied twice");
    assert_eq!(collection.pending_command_outcomes, applied);

    // Night B's sync records each command once, at night A.
    let synced = publish_night(
        &mut sink,
        &mut collection,
        &mut archive,
        &obs_dataset,
        night_b,
        &config.lifecycle,
    );
    assert!(matches!(synced, SyncOutcome::Synced { .. }), "{synced:?}");
    let night_a_column = Some(i64::from(night_a.0));
    let ids: Vec<i64> = fetched.iter().map(|c| c.id).collect();
    assert_eq!(
        command_rows(&mut client),
        [
            (ids[0], Some("reactivated".to_string()), night_a_column),
            (ids[1], Some("deleted".to_string()), night_a_column),
            (ids[2], Some("not_in_trash".to_string()), night_a_column),
        ]
    );
    assert_eq!(
        lifecycle::record_command_outcomes(&mut client, &collection.pending_command_outcomes)
            .expect("record again"),
        0,
        "recording twice changes nothing"
    );

    // The reactivated lineage is active again; the deleted one is gone from
    // the trash, the status table and the trajectory tables, and archived.
    let (status, _, trashed_at_night, was_reactivated, reactivated_at_night) =
        status_of(&mut client, &reactivated).expect("the reactivated lineage has a status row");
    assert_eq!(status, "active");
    assert_eq!(trashed_at_night, None);
    assert!(was_reactivated);
    assert_eq!(reactivated_at_night, night_a_column);
    assert_eq!(status_of(&mut client, &deleted), None);
    let n_deleted_branches = client
        .query_one(
            "SELECT count(*) FROM branches WHERE lineage_designation = $1",
            &[&deleted],
        )
        .expect("count branches")
        .get::<_, i64>(0);
    assert_eq!(n_deleted_branches, 0);
    let n_archived = client
        .query_one(
            "SELECT count(*) FROM archived_trajectories WHERE designation LIKE $1 || '-%'",
            &[&deleted],
        )
        .expect("count archived")
        .get::<_, i64>(0);
    assert!(n_archived >= 1, "the deleted lineage is archived");

    // Everything matches a `convert` of the same state.
    collection.archived = archive;
    assert_tables_match_convert_with(
        &mut client,
        &collection,
        &config.lifecycle,
        "lifecycle replay",
    );
}

#[test]
fn a_command_queued_in_the_database_is_applied_when_the_next_night_opens() {
    const FIRST_NIGHTS: usize = 15;
    let _database = lock_database();
    let (tmp, first, _) = load_nights(FIRST_NIGHTS);
    let (_tmp_all, all, _) = load_nights(FIRST_NIGHTS + 5);
    let config = aggressive_config(&tmp, "driver");
    let mut client = connect();
    reset_database(&mut client);

    let first_alerts = synthetic_alerts(&first);
    let first_ids: HashSet<i64> = first_alerts.iter().map(|a| a.dia_source_id).collect();
    replay(first_alerts, database(&database_url()), &config);

    let trashed: String = client
        .query_opt(
            "SELECT lineage_designation FROM lineage_status WHERE status = 'trashed' \
             ORDER BY lineage_designation LIMIT 1",
            &[],
        )
        .expect("read lineage_status")
        .expect("the first nights put a lineage in the trash")
        .get(0);
    client
        .execute(
            "INSERT INTO lineage_admin_commands (lineage_designation, action) \
             VALUES ($1, 'reactivate')",
            &[&trashed],
        )
        .expect("queue the command");

    // The stream resumes on the next nights: the command is read when a
    // night opens, applied, and recorded by that night's sync.
    let rest = synthetic_alerts(&all)
        .into_iter()
        .filter(|alert| !first_ids.contains(&alert.dia_source_id))
        .collect();
    replay(rest, database(&database_url()), &config);

    let (outcome, applied_at_night): (Option<String>, Option<i64>) = client
        .query_one(
            "SELECT outcome, applied_at_night FROM lineage_admin_commands",
            &[],
        )
        .map(|row| (row.get(0), row.get(1)))
        .expect("read the command");
    assert_eq!(outcome.as_deref(), Some("reactivated"));
    assert!(applied_at_night.is_some());
    let (_, _, _, was_reactivated, reactivated_at_night) =
        status_of(&mut client, &trashed).expect("the lineage has a status row");
    assert!(was_reactivated);
    assert_eq!(reactivated_at_night, applied_at_night);

    let collection = final_collection(&config);
    assert!(
        collection
            .published_branches()
            .any(|branch| branch.lineage_designation.as_str() == trashed
                && branch.reactivated_at.is_some()),
        "the engine tracks (or trashed again) the reactivated lineage"
    );
}
