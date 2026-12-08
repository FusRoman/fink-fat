//! Nightly sync of the 6 trajectory tables, for the streaming pipeline: by
//! **delta** in the common case, by a **full rewrite** when one was
//! requested, by a **reset** to another tracking run when that was
//! requested ([`crate::sync_state::plan_sync`]).
//!
//! # Why a delta
//!
//! The engine never reuses a `branch_id` and only rewrites the two anchor
//! fields of a kept branch (see [`crate::delta`]), so a night's change is
//! {branches created, branches removed, anchors moved}: proportional to the
//! lineages the night touched, not to the size of the tables.
//!
//! # Delta ([`apply_night_delta`])
//!
//! 1. [`read_branch_index`] reads what the tables hold, the caller computes
//!    the [`NightDelta`] ([`crate::delta::night_delta`]) and builds the rows
//!    of the created branches ([`TrajectoryRows::build_for`], with the
//!    [`ObsIndex`] of [`fetch_obs_index`]).
//! 2. [`apply_night_delta`] writes it, in **one** transaction:
//!    1. delete the removed branches from the 6 tables, children first;
//!    2. `COPY` the created branches into the live tables, indexes and
//!       foreign keys in place ([`copy_trajectory_rows`]);
//!    3. update the anchors of the mutated branches;
//!    4. write the lineage tables ([`write_lineage_tables`]:
//!       `lineage_status` by difference, outcomes of the applied admin
//!       commands, the pending night reports, `lineage_overview`);
//!    5. record the sync ([`sync_state::record_sync`]).
//!
//! Computed against what the tables hold, a delta also repairs tables that
//! diverged from the engine (a failed sync, a crash, a `convert` of another
//! snapshot) — as far as *which* branches they hold and their anchors go.
//!
//! # Full rewrite ([`rewrite_trajectory_tables`])
//!
//! A delta never rewrites a branch it keeps: rows built by an older
//! fink-fat (another family classification, other observation statistics…)
//! stay as they were. `fink-fat db resync` requests a rewrite of every row,
//! in one transaction: delete everything, `COPY` every branch, write the
//! lineage tables (`lineage_status` replaced, see [`write_lineage_tables`]),
//! record the sync. It writes the whole tables to the WAL and leaves their previous
//! rows dead until autovacuum reclaims them: a recourse, not a routine.
//!
//! # Reset to another run ([`reset_to_run`])
//!
//! A sync from an engine that does not continue the run the tables hold is
//! refused (see [`crate::sync_state`]). Once `fink-fat db adopt-run`
//! requested it, the next such sync takes the engine tables over, in one
//! transaction: the 6 trajectory tables and `archived_trajectories` are
//! rewritten with the engine's run (its live branches, its whole archive),
//! and the explorer's history is unlinked from the previous run's branches
//! ([`detach_explorer_history`]). `observations` is kept: an alert is the
//! same whatever run tracked it.
//!
//! # Trashed lineages
//!
//! The branches of the engine's trashed lineages stay in the tables (see
//! `BranchCollection::published_branches`): the delta, the rewrite and the
//! reset all write the live branches and the trashed ones.
//!
//! # Readers
//!
//! Postgres' MVCC makes each of these transactions atomic for readers: the explorer
//! sees the tables before or after the sync, never in between. Deletes,
//! `COPY` and updates only take row-level locks, compatible with its
//! `SELECT`s: no wait, no retry.
//!
//! # Preconditions
//!
//! `observations` holds every observation the written branches reference
//! (`branch_observations.obs_id`'s foreign key is checked row by row).
//!
//! # Maintenance
//!
//! Every night deletes as many rows as it inserts. The tables are created
//! with low autovacuum thresholds (`sql/migrations/V3__incremental_sync.sql`)
//! so dead rows are reclaimed and the planner statistics refreshed without
//! an explicit `VACUUM` / `ANALYZE` here, which would lengthen every sync by
//! a scan of the largest tables.

use indicatif::ProgressBar;
use postgres::{Client, GenericClient};

use crate::{
    SqlError,
    build::{ObsIndex, TrajectoryRows},
    copy::copy_archived_trajectories,
    delta::{AncestorFields, DbBranchIndex, NightDelta},
    lifecycle::StatusWrite,
    lineage_tables::{LineageSync, write_lineage_tables},
    load::copy_trajectory_rows,
    rows::ArchivedRow,
    sync_state::{self, SyncRecord},
};

/// Deletes of the removed branches, children before parents (each
/// statement takes the removed `branch_id`s as `$1`). `kf_state` is reached
/// through `hypotheses`, which is why it goes first.
const DELETE_REMOVED_BRANCHES: [&str; 6] = [
    "DELETE FROM branch_best_state WHERE branch_id = ANY($1)",
    "DELETE FROM kf_state WHERE hypothesis_id IN \
         (SELECT hypothesis_id FROM hypotheses WHERE branch_id = ANY($1))",
    "DELETE FROM hypotheses WHERE branch_id = ANY($1)",
    "DELETE FROM branch_observations WHERE branch_id = ANY($1)",
    "DELETE FROM kf_bank WHERE branch_id = ANY($1)",
    "DELETE FROM branches WHERE branch_id = ANY($1)",
];

/// Deletes of every row of the 6 tables, children before parents (a full
/// rewrite).
const DELETE_ALL_BRANCHES: &str = "DELETE FROM branch_best_state; DELETE FROM kf_state; \
     DELETE FROM hypotheses; DELETE FROM branch_observations; DELETE FROM kf_bank; \
     DELETE FROM branches;";

/// Unlinks the explorer's history from the branches of the previous run
/// (see [`detach_explorer_history`]).
const DETACH_EXPLORER_HISTORY: &str = "\
     UPDATE orbit_fits SET branch_id = NULL WHERE branch_id IS NOT NULL; \
     UPDATE cnd_queries SET branch_id = NULL WHERE branch_id IS NOT NULL; \
     UPDATE mpc_submissions SET branch_id = NULL WHERE branch_id IS NOT NULL; \
     UPDATE skybot_obs_status SET branch_id = NULL WHERE branch_id IS NOT NULL; \
     DELETE FROM orbit_fit_failures;";

/// Limits of a sync transaction (`SET LOCAL`: until its end). A long explorer
/// query must not make the sync queue forever (every query arriving after it
/// would queue too); the `COPY`s of a large night, or of a full rewrite,
/// legitimately run long.
const SYNC_LIMITS: &str = "SET LOCAL lock_timeout = '1min'; SET LOCAL statement_timeout = 0;";

/// Update of the anchors of the mutated branches, one array per column.
const UPDATE_ANCESTORS: &str = "UPDATE branches AS b \
     SET ancestor_at_scan_horizon = u.horizon, ancestor_creation_step = u.step \
     FROM unnest($1::bigint[], $2::bigint[], $3::bigint[]) AS u (branch_id, horizon, step) \
     WHERE b.branch_id = u.branch_id";

/// Row counts of an applied delta, for the caller's report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeltaCounts {
    /// Branches inserted.
    pub created: usize,
    /// Branches deleted.
    pub removed: usize,
    /// Branches whose anchors were updated.
    pub mutated: usize,
}

impl<T> From<&NightDelta<'_, T>> for DeltaCounts {
    fn from(delta: &NightDelta<'_, T>) -> Self {
        Self {
            created: delta.created.len(),
            removed: delta.removed.len(),
            mutated: delta.mutated.len(),
        }
    }
}

/// `(night_id, mjd_tt)` of the given observations, read from `observations`
/// — the [`ObsIndex`] [`TrajectoryRows::build_for`] needs to compute each
/// branch's statistics when the observations themselves are not in memory
/// (the streaming pipeline keeps only the open night's).
///
/// # Arguments
///
/// * `client` — a connection (or transaction).
/// * `ids` — observation ids to look up, typically
///   [`crate::build::referenced_obs_ids`]. Ids absent from the table are
///   simply missing from the result.
///
/// # Errors
///
/// [`SqlError::Postgres`] on query failure.
pub fn fetch_obs_index(client: &mut impl GenericClient, ids: &[i64]) -> Result<ObsIndex, SqlError> {
    let rows = client.query(
        "SELECT id, night_id, mjd_tt FROM observations WHERE id = ANY($1)",
        &[&ids],
    )?;
    Ok(rows
        .iter()
        .map(|row| (row.get(0), (row.get(1), row.get(2))))
        .collect())
}

/// What the trajectory tables hold: every `branch_id` with its anchors (one
/// scan of `branches`).
///
/// # Arguments
///
/// * `client` — a connection (or transaction).
///
/// # Errors
///
/// [`SqlError::Postgres`] on query failure.
pub fn read_branch_index(client: &mut impl GenericClient) -> Result<DbBranchIndex, SqlError> {
    Ok(client
        .query(
            "SELECT branch_id, ancestor_at_scan_horizon, ancestor_creation_step FROM branches",
            &[],
        )?
        .iter()
        .map(|row| {
            (
                row.get(0),
                AncestorFields {
                    ancestor_at_scan_horizon: row.get(1),
                    ancestor_creation_step: row.get(2),
                },
            )
        })
        .collect())
}

/// Write `delta` to the trajectory tables and record the sync, in one
/// transaction (see the [module doc](self#delta-apply_night_delta)).
///
/// # Arguments
///
/// * `client` — a connection, not in a transaction.
/// * `delta` — the difference to apply; only its `removed` and `mutated`
///   are read here.
/// * `created_rows` — the rows of `delta.created`
///   ([`TrajectoryRows::build_for`]).
/// * `lineage` — the lineage tables' writes of the engine's state
///   (`lineage_status` written by difference).
/// * `record` — what to record in `fink_fat_sync_state`.
///
/// # Returns
///
/// The row counts applied.
///
/// # Errors
///
/// [`SqlError::Postgres`] when a statement fails — notably a created branch
/// referencing an observation absent from `observations`, or a `branch_id`
/// already in the tables. The transaction is then dropped: the tables keep
/// their previous state, and the next sync computes a new delta.
pub fn apply_night_delta<T>(
    client: &mut Client,
    delta: &NightDelta<'_, T>,
    created_rows: &TrajectoryRows,
    lineage: &LineageSync,
    record: &SyncRecord,
) -> Result<DeltaCounts, SqlError> {
    let mut transaction = client.transaction()?;
    transaction.batch_execute(SYNC_LIMITS)?;

    if !delta.removed.is_empty() {
        for statement in DELETE_REMOVED_BRANCHES {
            transaction.execute(statement, &[&delta.removed])?;
        }
    }

    copy_trajectory_rows(&mut transaction, created_rows, &ProgressBar::hidden())?;

    if !delta.mutated.is_empty() {
        let (ids, (horizons, steps)): (Vec<i64>, (Vec<i64>, Vec<i64>)) = delta
            .mutated
            .iter()
            .map(|(branch_id, fields)| {
                (
                    *branch_id,
                    (
                        fields.ancestor_at_scan_horizon,
                        fields.ancestor_creation_step,
                    ),
                )
            })
            .unzip();
        transaction.execute(UPDATE_ANCESTORS, &[&ids, &horizons, &steps])?;
    }

    write_lineage_tables(&mut transaction, lineage, StatusWrite::Diff)?;
    sync_state::record_sync(&mut transaction, record)?;
    transaction.commit()?;
    Ok(DeltaCounts::from(delta))
}

/// Replace every row of the 6 trajectory tables by `rows` and record the
/// sync, in one transaction (see the [module doc](self#full-rewrite-rewrite_trajectory_tables)).
///
/// # Arguments
///
/// * `client` — a connection, not in a transaction.
/// * `rows` — the rows of every branch of the engine
///   ([`TrajectoryRows::build`]).
/// * `lineage` — the lineage tables' writes of the engine's state
///   (`lineage_status` replaced).
/// * `record` — what to record in `fink_fat_sync_state` (clears a requested
///   rewrite).
///
/// # Errors
///
/// [`SqlError::Postgres`] when a statement fails — notably a branch
/// referencing an observation absent from `observations`. The transaction
/// is then dropped: the tables keep their previous rows, and the rewrite
/// stays requested.
pub fn rewrite_trajectory_tables(
    client: &mut Client,
    rows: &TrajectoryRows,
    lineage: &LineageSync,
    record: &SyncRecord,
) -> Result<(), SqlError> {
    let mut transaction = client.transaction()?;
    transaction.batch_execute(SYNC_LIMITS)?;
    transaction.batch_execute(DELETE_ALL_BRANCHES)?;
    copy_trajectory_rows(&mut transaction, rows, &ProgressBar::hidden())?;
    write_lineage_tables(&mut transaction, lineage, StatusWrite::Replace)?;
    sync_state::record_sync(&mut transaction, record)?;
    transaction.commit()?;
    Ok(())
}

/// Reset the engine tables to another tracking run and record the sync, in
/// one transaction (see the
/// [module doc](self#reset-to-another-run-reset_to_run)).
///
/// # Arguments
///
/// * `client` — a connection, not in a transaction.
/// * `rows` — the rows of every live branch of the engine
///   ([`TrajectoryRows::build`]).
/// * `archived` — the rows of the run's whole archive
///   ([`crate::build::build_archived_rows`]).
/// * `lineage` — the lineage tables' writes of the engine's state
///   (`lineage_status` replaced).
/// * `record` — what to record in `fink_fat_sync_state`: the new run
///   (clears the reset request).
///
/// # Errors
///
/// [`SqlError::Postgres`] when a statement fails (see
/// [`rewrite_trajectory_tables`]). The transaction is then dropped: nothing
/// changes, and the reset stays requested.
pub fn reset_to_run(
    client: &mut Client,
    rows: &TrajectoryRows,
    archived: &[ArchivedRow],
    lineage: &LineageSync,
    record: &SyncRecord,
) -> Result<(), SqlError> {
    let mut transaction = client.transaction()?;
    transaction.batch_execute(SYNC_LIMITS)?;
    transaction.batch_execute(DELETE_ALL_BRANCHES)?;
    transaction.batch_execute("DELETE FROM archived_trajectories;")?;
    detach_explorer_history(&mut transaction)?;
    copy_trajectory_rows(&mut transaction, rows, &ProgressBar::hidden())?;
    copy_archived_trajectories(
        &mut transaction,
        "archived_trajectories",
        archived,
        &ProgressBar::hidden(),
    )?;
    write_lineage_tables(&mut transaction, lineage, StatusWrite::Replace)?;
    sync_state::record_sync(&mut transaction, record)?;
    transaction.commit()?;
    Ok(())
}

/// Unlink the explorer's history from the branches the engine tables held,
/// before they are replaced by those of another run (whose `branch_id`s
/// name other branches).
///
/// * `orbit_fits`, `cnd_queries`, `mpc_submissions`, `skybot_obs_status`:
///   `branch_id` set to `NULL`. The rows stay, still found by
///   `lineage_designation` (derived from the observations, not from an
///   id) or by `obs_id`.
/// * `orbit_fit_failures`: emptied — its rows mean nothing without their
///   branch; a failed fit is attempted again.
///
/// # Arguments
///
/// * `client` — the transaction of the reset.
///
/// # Errors
///
/// [`SqlError::Postgres`] on statement failure.
pub fn detach_explorer_history(client: &mut impl GenericClient) -> Result<(), SqlError> {
    client.batch_execute(DETACH_EXPLORER_HISTORY)?;
    Ok(())
}
