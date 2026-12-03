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
//!
//! # Same run, or refused
//!
//! A delta trusts that a `branch_id` names the same branch in the tables
//! and in the engine. The engine guarantees it within one tracking run
//! ([`RunId`]) only: a run restarted from an empty storage hands out the
//! same ids again, and a run resumed from an older snapshot hands out again
//! those issued after it. So each write records the run and its id
//! counters ([`RunPosition`]), and a sync from an engine that does not
//! continue them is refused ([`SyncPlan::Diverged`], see [`divergence`]):
//! the tables stay as they are, and the explorer's history (fits, checks,
//! submissions, linked by `branch_id`) stays linked to the branches it was
//! made for. `fink-fat db adopt-run` sets `reset_requested`
//! ([`request_reset`]): the next such sync then resets the tables to the
//! engine's run instead ([`SyncPlan::Reset`]).

use fink_fat_engine::topocentric_kf::branching::{IdCounters, RunId};
use postgres::GenericClient;

use crate::SqlError;

/// The single-row table this module reads and writes (see
/// `sql/migrations/V1__baseline.sql` and `V3__incremental_sync.sql`).
pub const SYNC_STATE_TABLE: &str = "fink_fat_sync_state";

/// Where a tracking run stands: its identity and the next ids it would hand
/// out. Recorded with every write, compared at every sync
/// ([`divergence`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunPosition {
    /// The run.
    pub run_id: RunId,
    /// Its id counters after the write.
    pub ids: IdCounters,
}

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
    /// Whether the next sync from another run resets the tables to it
    /// instead of being refused.
    pub reset_requested: bool,
    /// The run the tables hold, `None` before any run wrote them (or after
    /// a `convert` of a snapshot without one).
    pub run: Option<RunPosition>,
}

/// The engine state a sync would publish, as [`plan_sync`] needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineMark {
    /// The engine's run and counters.
    pub run: RunPosition,
    /// Its last closed night.
    pub night_id: i64,
}

/// Why the engine does not continue the run the tables hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Divergence {
    /// The tables hold another run: the engine restarted from an empty
    /// storage, or another engine writes to this database.
    OtherRun {
        /// The run of the tables.
        db: RunId,
        /// The run of the engine.
        engine: RunId,
    },
    /// Same run, but the engine is behind what the tables hold: it resumed
    /// from an older snapshot, and will hand out again ids the tables
    /// already use.
    OlderSnapshot {
        /// Counters and night recorded with the tables.
        db: IdCounters,
        /// Last night synced into the tables.
        db_night: Option<i64>,
        /// The engine's counters.
        engine: IdCounters,
        /// The engine's last closed night.
        engine_night: i64,
    },
}

impl std::fmt::Display for Divergence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OtherRun { db, engine } => write!(
                f,
                "the database holds the tracking run {db}, the engine runs {engine}"
            ),
            Self::OlderSnapshot {
                db,
                db_night,
                engine,
                engine_night,
            } => write!(
                f,
                "the engine resumed from an older snapshot of the run the database holds \
                 (database: night {db_night:?}, next ids {db:?}; engine: night {engine_night}, \
                 next ids {engine:?})"
            ),
        }
    }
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
    /// The engine diverges from the tables and a reset was requested: reset
    /// the engine tables to its run ([`crate::night_sync::reset_to_run`]).
    Reset,
    /// The engine diverges from the tables: write nothing.
    Diverged(Divergence),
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
    /// The run written, `None` for a `convert` of a snapshot without one.
    pub run: Option<RunPosition>,
}

/// Whether `engine` does not continue the run `db` recorded with the
/// tables at night `db_night` (see the
/// [module doc](self#same-run-or-refused)).
///
/// # Returns
///
/// * [`Divergence::OtherRun`] — the run ids differ;
/// * [`Divergence::OlderSnapshot`] — same run, but one of the engine's
///   counters, or its last closed night, is below what was recorded;
/// * `None` — the engine continues the run.
pub fn divergence(
    db: &RunPosition,
    db_night: Option<i64>,
    engine: &EngineMark,
) -> Option<Divergence> {
    if db.run_id != engine.run.run_id {
        return Some(Divergence::OtherRun {
            db: db.run_id,
            engine: engine.run.run_id,
        });
    }
    let ids = engine.run.ids;
    let behind = ids.next_branch_id < db.ids.next_branch_id
        || ids.next_lineage_id < db.ids.next_lineage_id
        || db_night.is_some_and(|night| engine.night_id < night);
    behind.then_some(Divergence::OlderSnapshot {
        db: db.ids,
        db_night,
        engine: ids,
        engine_night: engine.night_id,
    })
}

/// Choose how to sync the engine's state `engine` (see the
/// [module doc](self)).
///
/// # Arguments
///
/// * `state` — the current record, `None` if the table is empty.
/// * `engine` — the engine's run, counters and last closed night.
///
/// # Returns
///
/// In this order:
/// * [`SyncPlan::Reset`] / [`SyncPlan::Diverged`] — the engine does not
///   continue the recorded run ([`divergence`]), with / without a reset
///   requested. Checked first: no other write may mix two runs.
/// * [`SyncPlan::Full`] — a rewrite was requested, even when the night is
///   already synced.
/// * [`SyncPlan::UpToDate`] — the record is at the engine's night or later.
/// * [`SyncPlan::Delta`] — otherwise, including without a record or a
///   recorded run: the first sync adopts the engine's run, and a delta
///   against empty tables inserts every branch.
pub fn plan_sync(state: Option<&SyncState>, engine: &EngineMark) -> SyncPlan {
    let Some(state) = state else {
        return SyncPlan::Delta;
    };
    if let Some(diverged) = state
        .run
        .and_then(|db| divergence(&db, state.last_synced_night, engine))
    {
        return if state.reset_requested {
            SyncPlan::Reset
        } else {
            SyncPlan::Diverged(diverged)
        };
    }
    if state.resync_requested {
        SyncPlan::Full
    } else if state
        .last_synced_night
        .is_some_and(|last| last >= engine.night_id)
    {
        SyncPlan::UpToDate
    } else {
        SyncPlan::Delta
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
                "SELECT last_synced_night, sync_generation, resync_requested, reset_requested, \
                        run_id, next_branch_id, next_lineage_id \
                 FROM {SYNC_STATE_TABLE}"
            ),
            &[],
        )?
        .map(|row| {
            let run_id: Option<uuid::Uuid> = row.get(4);
            let next_branch_id: Option<i64> = row.get(5);
            let next_lineage_id: Option<i64> = row.get(6);
            SyncState {
                last_synced_night: row.get(0),
                sync_generation: row.get(1),
                resync_requested: row.get(2),
                reset_requested: row.get(3),
                run: run_position(run_id, next_branch_id, next_lineage_id),
            }
        }))
}

/// The [`RunPosition`] stored as its three columns, `None` unless all three
/// are set.
fn run_position(
    run_id: Option<uuid::Uuid>,
    next_branch_id: Option<i64>,
    next_lineage_id: Option<i64>,
) -> Option<RunPosition> {
    Some(RunPosition {
        run_id: RunId(run_id?.as_u128()),
        ids: IdCounters {
            next_branch_id: u64::try_from(next_branch_id?).ok()?,
            next_lineage_id: u64::try_from(next_lineage_id?).ok()?,
        },
    })
}

/// Record a write of the trajectory tables: `record`, the current size of
/// `archived_trajectories`, the commit time, the next `sync_generation`, and
/// no rewrite nor reset requested any more.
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
    let run_id = record.run.map(|run| uuid::Uuid::from_u128(run.run_id.0));
    let next_branch_id = record.run.map(|run| run.ids.next_branch_id as i64);
    let next_lineage_id = record.run.map(|run| run.ids.next_lineage_id as i64);
    client.execute(
        &format!(
            "INSERT INTO {SYNC_STATE_TABLE} \
                 (last_synced_night, synced_at, sync_generation, resync_requested, \
                  reset_requested, n_branches, n_lineages, n_archived, \
                  run_id, next_branch_id, next_lineage_id) \
             VALUES ($1, now(), 1, FALSE, FALSE, $2, $3, \
                     (SELECT count(*) FROM archived_trajectories), $4, $5, $6) \
             ON CONFLICT (singleton) DO UPDATE SET \
                 last_synced_night = EXCLUDED.last_synced_night, \
                 synced_at = EXCLUDED.synced_at, \
                 sync_generation = {SYNC_STATE_TABLE}.sync_generation + 1, \
                 resync_requested = FALSE, \
                 reset_requested = FALSE, \
                 n_branches = EXCLUDED.n_branches, \
                 n_lineages = EXCLUDED.n_lineages, \
                 n_archived = EXCLUDED.n_archived, \
                 run_id = EXCLUDED.run_id, \
                 next_branch_id = EXCLUDED.next_branch_id, \
                 next_lineage_id = EXCLUDED.next_lineage_id"
        ),
        &[
            &record.last_synced_night,
            &record.n_branches,
            &record.n_lineages,
            &run_id,
            &next_branch_id,
            &next_lineage_id,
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
    request(client, "resync_requested")
}

/// Make the next sync from an engine that does not continue the recorded
/// run reset the engine tables to its run instead of being refused (see
/// [`plan_sync`]). Without such a sync, nothing happens; the next write of
/// any kind clears the request.
///
/// Creates the record if there is none yet.
///
/// # Arguments
///
/// * `client` — a connection (or transaction).
///
/// # Errors
///
/// [`SqlError::Postgres`] on statement failure.
pub fn request_reset(client: &mut impl GenericClient) -> Result<(), SqlError> {
    request(client, "reset_requested")
}

/// Set the boolean `column` of the record, creating the record if needed.
fn request(client: &mut impl GenericClient, column: &str) -> Result<(), SqlError> {
    client.execute(
        &format!(
            "INSERT INTO {SYNC_STATE_TABLE} (last_synced_night, sync_generation, {column}) \
             VALUES (NULL, 0, TRUE) \
             ON CONFLICT (singleton) DO UPDATE SET {column} = TRUE"
        ),
        &[],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUN: RunId = RunId(1);

    fn ids(next_branch_id: u64, next_lineage_id: u64) -> IdCounters {
        IdCounters {
            next_branch_id,
            next_lineage_id,
        }
    }

    fn position(run_id: RunId, next_branch_id: u64, next_lineage_id: u64) -> RunPosition {
        RunPosition {
            run_id,
            ids: ids(next_branch_id, next_lineage_id),
        }
    }

    /// The engine of run [`RUN`] at night `night_id`, counters `(100, 10)`.
    fn engine(night_id: i64) -> EngineMark {
        EngineMark {
            run: position(RUN, 100, 10),
            night_id,
        }
    }

    /// A record of run [`RUN`] at counters `(100, 10)`.
    fn state(last: Option<i64>, resync_requested: bool) -> SyncState {
        SyncState {
            last_synced_night: last,
            sync_generation: 3,
            resync_requested,
            reset_requested: false,
            run: Some(position(RUN, 100, 10)),
        }
    }

    /// Empty tables (fresh database): a delta inserts every branch.
    #[test]
    fn without_a_record_the_sync_is_a_delta() {
        assert_eq!(plan_sync(None, &engine(10)), SyncPlan::Delta);
    }

    #[test]
    fn a_requested_rewrite_happens_even_when_up_to_date() {
        assert_eq!(
            plan_sync(Some(&state(Some(10), true)), &engine(10)),
            SyncPlan::Full
        );
        assert_eq!(
            plan_sync(Some(&state(Some(10), true)), &engine(11)),
            SyncPlan::Full
        );
        assert_eq!(
            plan_sync(Some(&state(None, true)), &engine(11)),
            SyncPlan::Full
        );
    }

    #[test]
    fn a_night_already_synced_is_up_to_date() {
        assert_eq!(
            plan_sync(Some(&state(Some(10), false)), &engine(10)),
            SyncPlan::UpToDate
        );
    }

    #[test]
    fn a_later_night_is_a_delta() {
        assert_eq!(
            plan_sync(Some(&state(Some(10), false)), &engine(11)),
            SyncPlan::Delta
        );
    }

    /// After a `convert`, or the migration that recreated the tables (no
    /// synced night), a delta brings them to the engine's state.
    #[test]
    fn without_a_synced_night_the_sync_is_a_delta() {
        assert_eq!(
            plan_sync(Some(&state(None, false)), &engine(11)),
            SyncPlan::Delta
        );
    }

    /// No run recorded yet (fresh tables, `convert` of an old snapshot):
    /// the first sync adopts the engine's run.
    #[test]
    fn a_record_without_a_run_is_adopted() {
        let mut no_run = state(Some(10), false);
        no_run.run = None;
        no_run.reset_requested = true;
        assert_eq!(plan_sync(Some(&no_run), &engine(11)), SyncPlan::Delta);
    }

    #[test]
    fn the_same_run_further_on_continues() {
        let db = position(RUN, 100, 10);
        assert_eq!(divergence(&db, Some(10), &engine(10)), None);
        let further = EngineMark {
            run: position(RUN, 150, 12),
            night_id: 11,
        };
        assert_eq!(divergence(&db, Some(10), &further), None);
        assert_eq!(divergence(&db, None, &engine(3)), None, "after a convert");
    }

    #[test]
    fn another_run_diverges() {
        let db = position(RunId(2), 100, 10);
        assert_eq!(
            divergence(&db, Some(10), &engine(11)),
            Some(Divergence::OtherRun {
                db: RunId(2),
                engine: RUN
            })
        );
    }

    /// Either counter, or the night, below the record: an older snapshot.
    #[test]
    fn an_older_snapshot_of_the_same_run_diverges() {
        for (db, db_night) in [
            (position(RUN, 101, 10), Some(10)),
            (position(RUN, 100, 11), Some(10)),
            (position(RUN, 100, 10), Some(11)),
        ] {
            assert_eq!(
                divergence(&db, db_night, &engine(10)),
                Some(Divergence::OlderSnapshot {
                    db: db.ids,
                    db_night,
                    engine: ids(100, 10),
                    engine_night: 10,
                }),
                "{db:?} at night {db_night:?}"
            );
        }
    }

    /// A divergence wins over every other request, and only a reset request
    /// turns it into a write.
    #[test]
    fn a_diverging_engine_is_refused_unless_a_reset_was_requested() {
        let mut other = state(Some(10), true);
        other.run = Some(position(RunId(2), 100, 10));
        assert!(matches!(
            plan_sync(Some(&other), &engine(11)),
            SyncPlan::Diverged(Divergence::OtherRun { .. })
        ));
        other.reset_requested = true;
        assert_eq!(plan_sync(Some(&other), &engine(11)), SyncPlan::Reset);
    }

    /// A reset requested while the engine continues the run changes
    /// nothing (and the next write clears it).
    #[test]
    fn a_reset_request_without_divergence_is_ignored() {
        let mut requested = state(Some(10), false);
        requested.reset_requested = true;
        assert_eq!(plan_sync(Some(&requested), &engine(11)), SyncPlan::Delta);
        assert_eq!(plan_sync(Some(&requested), &engine(10)), SyncPlan::UpToDate);
    }

    #[test]
    fn a_run_position_needs_its_three_columns() {
        let uuid = uuid::Uuid::from_u128(7);
        assert_eq!(
            run_position(Some(uuid), Some(5), Some(2)),
            Some(position(RunId(7), 5, 2))
        );
        assert_eq!(run_position(None, Some(5), Some(2)), None);
        assert_eq!(run_position(Some(uuid), None, Some(2)), None);
        assert_eq!(run_position(Some(uuid), Some(5), None), None);
    }

    #[test]
    fn a_divergence_tells_both_sides() {
        let message = Divergence::OtherRun {
            db: RunId(2),
            engine: RunId(3),
        }
        .to_string();
        assert!(message.contains(&RunId(2).to_string()), "{message}");
        assert!(message.contains(&RunId(3).to_string()), "{message}");
    }
}
