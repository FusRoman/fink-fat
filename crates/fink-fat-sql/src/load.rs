//! Bulk loads: the full reload of `convert` ([`write_bulk_tables`]), its
//! load of the 6 trajectory tables ([`load_trajectory_tables`]), and the
//! `COPY` of their rows it shares with the nightly sync
//! ([`copy_trajectory_rows`]).

use fink_fat_engine::{
    engine_config::lifecycle_config::LifecycleConfig, topocentric_kf::branching::BranchCollection,
};
use indicatif::ProgressBar;
use postgres::Transaction;

use crate::{
    SqlError,
    build::{self, TrajectoryRows},
    copy, delta,
    lifecycle::StatusWrite,
    lineage_tables::{LineageSync, write_lineage_tables},
    night_sync,
    rows::ObservationRow,
    schema,
    sync_state::{self, EngineMark, RunPosition, SyncRecord},
};

/// Empties every table `convert` loads, in one statement: the foreign keys
/// between them need no `CASCADE` when all are truncated together.
const TRUNCATE_LOADED_TABLES: &str = "TRUNCATE TABLE branch_best_state, kf_state, hypotheses, \
     branch_observations, kf_bank, branches, archived_trajectories, observations;";

/// Loads `rows` into the 6 (empty) trajectory tables, `convert`'s bulk
/// path.
///
/// # Steps
/// 1. Drop the secondary indexes and foreign keys
///    ([`schema::drop_trajectory_constraints`]): a secondary index or FK
///    maintained row by row as `COPY` streams in turns a bulk load into
///    millions of b-tree insertions and FK lookups, while built once against
///    data already in place it is a single sort or scan. Primary keys stay:
///    they guarantee uniqueness during the load.
/// 2. `COPY` the rows ([`copy_trajectory_rows`]).
/// 3. Rebuild the indexes and foreign keys
///    ([`schema::restore_trajectory_constraints`]). This validates
///    `branch_observations.obs_id` against `observations`, which must
///    therefore already hold every referenced observation.
/// 4. `ANALYZE` the 6 tables.
///
/// # Arguments
///
/// * `transaction` — the load transaction.
/// * `rows` — see [`TrajectoryRows::build`].
/// * `pb` — progress bar, ticked once per row (pass
///   [`ProgressBar::hidden`] for an unattended run).
///
/// # Errors
///
/// [`SqlError::Postgres`] on any statement failure — notably a branch
/// observation absent from `observations` (step 3).
pub fn load_trajectory_tables(
    transaction: &mut Transaction<'_>,
    rows: &TrajectoryRows,
    pb: &ProgressBar,
) -> Result<(), SqlError> {
    schema::drop_trajectory_constraints(transaction)?;
    copy_trajectory_rows(transaction, rows, pb)?;
    pb.println("Rebuilding trajectory indexes/constraints...");
    schema::restore_trajectory_constraints(transaction)?;
    pb.println("Refreshing trajectory planner statistics (ANALYZE)...");
    schema::analyze_trajectory_tables(transaction)?;
    Ok(())
}

/// `COPY`s `rows` into the 6 trajectory tables, parents first. Each `kf_state` row's dynamical family is
/// classified once (in parallel) and shared by `kf_state` and
/// `branch_best_state`.
///
/// Leaves the tables' indexes and foreign keys alone: `convert`'s bulk load
/// drops them around this call ([`load_trajectory_tables`]); the nightly
/// sync inserts with them in place ([`crate::night_sync`]).
///
/// # Arguments
///
/// * `transaction` — the load transaction.
/// * `rows` — see [`TrajectoryRows::build_for`].
/// * `pb` — progress bar, ticked once per row.
///
/// # Errors
///
/// [`SqlError::Postgres`] on any `COPY` failure, e.g. a duplicate key or,
/// with the foreign keys in place, an observation absent from
/// `observations`.
pub fn copy_trajectory_rows(
    transaction: &mut Transaction<'_>,
    rows: &TrajectoryRows,
    pb: &ProgressBar,
) -> Result<(), SqlError> {
    copy::copy_branches(transaction, &rows.branches, pb)?;
    copy::copy_kf_bank(transaction, &rows.kf_bank, pb)?;
    copy::copy_branch_observations(transaction, &rows.branch_observations, pb)?;
    copy::copy_hypotheses(transaction, &rows.hypotheses, pb)?;
    let classifications = copy::classify_kf_state_rows(&rows.kf_state);
    copy::copy_kf_state(transaction, &rows.kf_state, &classifications, pb)?;
    copy::copy_branch_best_state(
        transaction,
        &rows.best_state,
        &rows.kf_state,
        &classifications,
        pb,
    )?;
    Ok(())
}

/// Whether loading a snapshot of run `loaded` replaces tables that held the
/// run `recorded` in a way the explorer's links by `branch_id` do not
/// survive (see [`sync_state::divergence`]): another run, an older snapshot
/// of the same one, or a snapshot without a run over tables that had one.
/// Pure.
fn replaces_another_run(recorded: Option<&RunPosition>, loaded: Option<&RunPosition>) -> bool {
    match (recorded, loaded) {
        (None, _) => false,
        (Some(_), None) => true,
        // No night: a `convert` has none to compare.
        (Some(recorded), Some(&run)) => {
            sync_state::divergence(recorded, None, &EngineMark { run, night_id: 0 }).is_some()
        }
    }
}

/// Full reload: loads `branch_collection` and `observation_rows` into the
/// Postgres database at `database_url`, replacing whatever the 8 loaded
/// tables, `lineage_status` and `lineage_overview` held.
///
/// # Steps
/// 0. Migrate the persistent tables to the latest schema version
///    ([`schema::migrate`], its own transaction).
/// 1. `TRUNCATE` the 8 loaded tables.
/// 2. Drop `observations`' secondary index.
/// 3. `COPY` `observations` — before the trajectory tables, so that
///    `branch_observations.obs_id`'s foreign key is satisfied when it is
///    rebuilt.
/// 4. Load the trajectory tables ([`load_trajectory_tables`]).
/// 5. `COPY` `archived_trajectories`.
/// 6. Rebuild `observations`' index and `ANALYZE` the two remaining tables.
/// 7. If the snapshot does not continue the run the tables held
///    ([`sync_state::divergence`]), unlink the explorer's history from the
///    replaced branches ([`night_sync::detach_explorer_history`]).
/// 8. Write the lineage tables ([`write_lineage_tables`]): replace
///    `lineage_status`, record the outcomes of the snapshot's applied admin
///    commands, write its pending night reports (nights already in
///    `night_summary` kept), recompute `lineage_overview`. The per-night
///    tables are history: never truncated.
/// 9. Record the load in `fink_fat_sync_state` ([`sync_state::record_sync`],
///    no synced night, the snapshot's run): the explorer sees a new
///    `sync_generation`.
///
/// Steps 1 – 9 run in a single transaction: a failure partway through
/// leaves the previous contents untouched; a migration applied by step 0
/// stays applied. The explorer's reads of these tables wait for the commit
/// (`TRUNCATE` holds `ACCESS EXCLUSIVE`).
///
/// # Arguments
///
/// * `branch_collection` — the loaded snapshot to convert (`branches` and
///   `trashed`, whose branches are all loaded, and `archived` holding the
///   run's whole archive).
/// * `lifecycle_config` — the class thresholds of `lineage_status`.
/// * `observation_rows` — every observation to load into `observations`;
///   also the source of each branch's [`build::ObsStats`].
/// * `database_url` — a Postgres connection string
///   (`postgres://user:pass@host/db`); never logged, even at the generic
///   "connecting" progress message, since it may embed a plaintext password.
///
/// # Errors
///
/// [`SqlError::Migration`] when step 0 fails (see [`schema::migrate`]).
/// [`SqlError::HypothesisIdOverflow`] when a `branch_id` is too large (see
/// [`TrajectoryRows::build_for`]).
/// [`SqlError::Postgres`] when connecting to Postgres or any statement
/// within the transaction fails. The transaction is never explicitly rolled
/// back on error: dropping it without a `commit()` is enough for Postgres to
/// discard every change made so far.
pub fn write_bulk_tables(
    branch_collection: &BranchCollection,
    lifecycle_config: &LifecycleConfig,
    observation_rows: &[ObservationRow],
    database_url: &str,
) -> Result<(), SqlError> {
    // Keyed by `ObservationRow::id` (== `BranchObservationRow::obs_id`), so
    // each branch's arc/night-count/inter-night-gap stats can be computed
    // once here in Rust, up front, instead of re-derived by Postgres on
    // every homepage sort — see `build::compute_obs_stats`.
    let obs_index: build::ObsIndex = observation_rows
        .iter()
        .map(|r| (r.id, (r.night_id, r.mjd_tt)))
        .collect();

    let trajectory_rows = TrajectoryRows::build(branch_collection, &obs_index)?;
    let archived_rows = build::build_archived_rows(&branch_collection.archived);

    let total_rows = observation_rows.len() + trajectory_rows.len() + archived_rows.len();
    let pb = copy::build_progress_bar(total_rows);

    // `database_url` may embed a plaintext password (`postgres://user:pw@host/db`)
    // — never logged, even at this generic "connecting" granularity.
    pb.println("Connecting to Postgres...");
    let mut client = crate::connect(database_url, None)?;

    // 0.
    pb.println("Migrating schema...");
    schema::migrate(&mut client)?;

    let mut transaction = client.transaction()?;

    // 1.
    pb.println("Truncating the loaded tables...");
    transaction.batch_execute(TRUNCATE_LOADED_TABLES)?;

    // 2.
    schema::drop_observations_indexes(&mut transaction)?;

    // 3. – 5.
    copy::copy_observations(&mut transaction, "observations", observation_rows, &pb)?;
    load_trajectory_tables(&mut transaction, &trajectory_rows, &pb)?;
    copy::copy_archived_trajectories(
        &mut transaction,
        "archived_trajectories",
        &archived_rows,
        &pb,
    )?;

    // 6.
    pb.println("Rebuilding observations index, refreshing statistics...");
    schema::restore_observations_indexes(&mut transaction)?;
    schema::analyze_observation_and_archive_tables(&mut transaction)?;

    // 7.
    let run = branch_collection.run_id.map(|run_id| RunPosition {
        run_id,
        ids: branch_collection.ids,
    });
    let recorded = sync_state::read_sync_state(&mut transaction)?.and_then(|state| state.run);
    if replaces_another_run(recorded.as_ref(), run.as_ref()) {
        pb.println("Unlinking the explorer's history from the previous run's branches...");
        night_sync::detach_explorer_history(&mut transaction)?;
    }

    // 8.
    write_lineage_tables(
        &mut transaction,
        &LineageSync::of(branch_collection, lifecycle_config),
        StatusWrite::Replace,
    )?;

    // 9. No synced night: the stream's next sync applies a delta from here.
    sync_state::record_sync(
        &mut transaction,
        &SyncRecord {
            last_synced_night: None,
            n_branches: trajectory_rows.branches.len() as i64,
            n_lineages: delta::lineage_count(branch_collection.published_branches()) as i64,
            run,
        },
    )?;

    pb.println("Committing transaction...");
    transaction.commit()?;
    pb.finish_with_message("SQL export complete");
    Ok(())
}

#[cfg(test)]
mod tests {
    use fink_fat_engine::topocentric_kf::branching::{IdCounters, RunId};

    use super::*;

    fn position(run_id: u128, next_branch_id: u64) -> RunPosition {
        RunPosition {
            run_id: RunId(run_id),
            ids: IdCounters {
                next_branch_id,
                next_lineage_id: 1,
            },
        }
    }

    #[test]
    fn only_a_load_from_another_run_unlinks_the_explorer_history() {
        let recorded = position(1, 10);
        assert!(!replaces_another_run(None, Some(&recorded)), "fresh tables");
        assert!(!replaces_another_run(None, None));
        assert!(!replaces_another_run(Some(&recorded), Some(&recorded)));
        assert!(!replaces_another_run(
            Some(&recorded),
            Some(&position(1, 20))
        ));
        assert!(replaces_another_run(
            Some(&recorded),
            Some(&position(2, 20))
        ));
        assert!(replaces_another_run(Some(&recorded), Some(&position(1, 5))));
        assert!(replaces_another_run(Some(&recorded), None));
    }
}
