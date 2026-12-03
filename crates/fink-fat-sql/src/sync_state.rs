//! `fink_fat_sync_state`: the single-row record of the last write of the
//! trajectory tables, and the choice it drives between a nightly delta and a
//! full rewrite ([`plan_sync`]).
//!
//! # Who writes it
//!
//! Every writer of the trajectory tables records itself here, **in the
//! transaction of its write** ([`record_sync`]):
//!
//! | Writer | `last_synced_night` |
//! |--------|---------------------|
//! | nightly sync, delta or full rewrite ([`crate::night_sync`]) | the night synced |
//! | `convert` ([`crate::write_bulk_tables`]) | `NULL` |
//!
//! Each write increments `sync_generation`, which readers (the explorer's
//! homepage) compare to notice new data, and clears `resync_requested`.
//!
//! # Delta or full rewrite
//!
//! A delta rewrites only the branches the engine replaced: the rows of the
//! branches it keeps stay as an older fink-fat built them. When those rows
//! must be rebuilt (a change in how a column is computed), `fink-fat db
//! resync` sets `resync_requested` ([`request_full_resync`]), and the next
//! sync rewrites every row instead.

use postgres::GenericClient;

use crate::SqlError;

/// The single-row table this module reads and writes (see
/// `sql/migrations/V1__baseline.sql` and `V3__incremental_sync.sql`).
pub const SYNC_STATE_TABLE: &str = "fink_fat_sync_state";

/// The columns of [`SYNC_STATE_TABLE`] [`plan_sync`] decides on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyncState {
    /// Last night synced, `None` after a `convert` or a migration that
    /// recreated the tables.
    pub last_synced_night: Option<i64>,
    /// Number of writes of the trajectory tables so far.
    pub sync_generation: i64,
    /// Whether the next sync must rewrite every row.
    pub resync_requested: bool,
}

/// How a nightly sync brings the trajectory tables to the engine's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPlan {
    /// The tables already hold this night (or a later one): nothing to do.
    UpToDate,
    /// Write the difference between the tables and the engine's branches
    /// ([`crate::night_sync::apply_night_delta`]).
    Delta,
    /// Rewrite every row ([`crate::night_sync::rewrite_trajectory_tables`]).
    Full,
}

/// What a write of the trajectory tables records in [`SYNC_STATE_TABLE`]
/// (see [`record_sync`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyncRecord {
    /// The night synced, `None` for a `convert`.
    pub last_synced_night: Option<i64>,
    /// Rows of `branches` after the write.
    pub n_branches: i64,
    /// Distinct lineages among them.
    pub n_lineages: i64,
}

/// Choose how to sync night `night_id` (see the
/// [module doc](self#delta-or-full-rewrite)).
///
/// # Arguments
///
/// * `state` — the current record, `None` if the table is empty.
/// * `night_id` — the engine's last closed night.
///
/// # Returns
///
/// * [`SyncPlan::Full`] — a rewrite was requested. Checked first, so it
///   happens even when the night is already synced.
/// * [`SyncPlan::UpToDate`] — the record is at `night_id` or later.
/// * [`SyncPlan::Delta`] — otherwise, including without a record: a delta
///   against empty tables inserts every branch.
pub fn plan_sync(state: Option<&SyncState>, night_id: i64) -> SyncPlan {
    match state {
        Some(state) if state.resync_requested => SyncPlan::Full,
        Some(state) if state.last_synced_night.is_some_and(|last| last >= night_id) => {
            SyncPlan::UpToDate
        }
        _ => SyncPlan::Delta,
    }
}

/// Read the record, `None` if no write ever completed (nor was requested).
///
/// # Arguments
///
/// * `client` — a connection (or transaction).
///
/// # Errors
///
/// [`SqlError::Postgres`] on query failure (e.g. the migrations were not
/// applied: run [`crate::schema::migrate`] first).
pub fn read_sync_state(client: &mut impl GenericClient) -> Result<Option<SyncState>, SqlError> {
    Ok(client
        .query_opt(
            &format!(
                "SELECT last_synced_night, sync_generation, resync_requested \
                 FROM {SYNC_STATE_TABLE}"
            ),
            &[],
        )?
        .map(|row| SyncState {
            last_synced_night: row.get(0),
            sync_generation: row.get(1),
            resync_requested: row.get(2),
        }))
}

/// Record a write of the trajectory tables: `record`, the current size of
/// `archived_trajectories`, the commit time, the next `sync_generation`, and
/// no rewrite requested any more.
///
/// Must run in the transaction of the write itself, after it, so readers
/// see the new tables and the new generation together.
///
/// # Arguments
///
/// * `client` — the write's transaction.
/// * `record` — see [`SyncRecord`].
///
/// # Errors
///
/// [`SqlError::Postgres`] on statement failure.
pub fn record_sync(client: &mut impl GenericClient, record: &SyncRecord) -> Result<(), SqlError> {
    client.execute(
        &format!(
            "INSERT INTO {SYNC_STATE_TABLE} \
                 (last_synced_night, synced_at, sync_generation, resync_requested, \
                  n_branches, n_lineages, n_archived) \
             VALUES ($1, now(), 1, FALSE, $2, $3, (SELECT count(*) FROM archived_trajectories)) \
             ON CONFLICT (singleton) DO UPDATE SET \
                 last_synced_night = EXCLUDED.last_synced_night, \
                 synced_at = EXCLUDED.synced_at, \
                 sync_generation = {SYNC_STATE_TABLE}.sync_generation + 1, \
                 resync_requested = FALSE, \
                 n_branches = EXCLUDED.n_branches, \
                 n_lineages = EXCLUDED.n_lineages, \
                 n_archived = EXCLUDED.n_archived"
        ),
        &[
            &record.last_synced_night,
            &record.n_branches,
            &record.n_lineages,
        ],
    )?;
    Ok(())
}

/// Make the next sync rewrite every row of the trajectory tables instead of
/// applying a delta (see [`plan_sync`]): the recourse when their rows were
/// built by an older fink-fat, or are suspected to diverge from the engine
/// in a way the delta does not repair.
///
/// Creates the record if there is none yet (it then holds no synced night
/// and generation `0`).
///
/// # Arguments
///
/// * `client` — a connection (or transaction).
///
/// # Errors
///
/// [`SqlError::Postgres`] on statement failure.
pub fn request_full_resync(client: &mut impl GenericClient) -> Result<(), SqlError> {
    client.execute(
        &format!(
            "INSERT INTO {SYNC_STATE_TABLE} (last_synced_night, sync_generation, resync_requested) \
             VALUES (NULL, 0, TRUE) \
             ON CONFLICT (singleton) DO UPDATE SET resync_requested = TRUE"
        ),
        &[],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(last: Option<i64>, resync_requested: bool) -> SyncState {
        SyncState {
            last_synced_night: last,
            sync_generation: 3,
            resync_requested,
        }
    }

    /// Empty tables (fresh database): a delta inserts every branch.
    #[test]
    fn without_a_record_the_sync_is_a_delta() {
        assert_eq!(plan_sync(None, 10), SyncPlan::Delta);
    }

    #[test]
    fn a_requested_rewrite_happens_even_when_up_to_date() {
        assert_eq!(plan_sync(Some(&state(Some(10), true)), 10), SyncPlan::Full);
        assert_eq!(plan_sync(Some(&state(Some(10), true)), 11), SyncPlan::Full);
        assert_eq!(plan_sync(Some(&state(None, true)), 11), SyncPlan::Full);
    }

    #[test]
    fn a_night_already_synced_is_up_to_date() {
        assert_eq!(
            plan_sync(Some(&state(Some(10), false)), 10),
            SyncPlan::UpToDate
        );
        assert_eq!(
            plan_sync(Some(&state(Some(10), false)), 9),
            SyncPlan::UpToDate
        );
    }

    #[test]
    fn a_later_night_is_a_delta() {
        assert_eq!(
            plan_sync(Some(&state(Some(10), false)), 11),
            SyncPlan::Delta
        );
    }

    /// After a `convert`, or the migration that recreated the tables (no
    /// synced night), a delta brings them to the engine's state.
    #[test]
    fn without_a_synced_night_the_sync_is_a_delta() {
        assert_eq!(plan_sync(Some(&state(None, false)), 11), SyncPlan::Delta);
    }
}
