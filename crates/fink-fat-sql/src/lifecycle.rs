//! Lineage lifecycle in the database: `lineage_status`, mirror of the
//! engine's lineage classes and trash, and `lineage_admin_commands`, the
//! queue of admin commands on trashed lineages (see
//! `sql/migrations/V4__lineage_lifecycle.sql` and the engine's
//! [`lifecycle`](fink_fat_engine::topocentric_kf::branching::lifecycle)
//! module).
//!
//! # `lineage_status`
//!
//! One row per lineage present in the trajectory tables (live or trashed),
//! built from the collection by pure functions ([`lineage_facts`],
//! [`build_lineage_status_rows`]) and written in the transaction of every
//! write of the trajectory tables ([`write_lifecycle`]):
//!
//! * a nightly delta writes the difference with what the table holds
//!   ([`diff_lineage_status`]) — like the delta of the trajectory tables, it
//!   also repairs a table that diverged;
//! * a full rewrite, a reset and `convert` replace every row.
//!
//! # `lineage_admin_commands`
//!
//! The streaming pipeline reads the pending commands when it opens a night
//! ([`fetch_pending_commands`]); the engine applies them and remembers their
//! outcomes until they are recorded, by the transaction of the sync that
//! publishes their effect ([`record_command_outcomes`], through
//! [`write_lifecycle`]). Recording is idempotent: only a command still
//! pending is updated.

use std::collections::{BTreeMap, HashMap, HashSet};

use fink_fat_engine::{
    engine_config::lifecycle_config::LifecycleConfig,
    topocentric_kf::branching::{
        AdminAction, AdminCommand, AppliedCommand, BranchCollection, BranchId, LifecycleMark,
        LineageClass, StaleReason, lifecycle::classify_branch,
    },
};
use postgres::GenericClient;

use crate::{SqlError, rows::LineageStatusRow};

/// `lineage_status.status` of a tracked lineage.
pub const STATUS_ACTIVE: &str = "active";

/// `lineage_status.status` of a trashed lineage.
pub const STATUS_TRASHED: &str = "trashed";

/// Columns of `lineage_status`, in the order of [`LineageStatusRow`].
const STATUS_COLUMNS: &str = "lineage_designation, lineage_id, status, class, trashed_at_night, \
     trash_reason, reactivated, reactivated_at_night";

/// Insert or update of `lineage_status` rows, one array per column.
const UPSERT_STATUS: &str = "INSERT INTO lineage_status (lineage_designation, lineage_id, status, \
     class, trashed_at_night, trash_reason, reactivated, reactivated_at_night) \
     SELECT * FROM unnest($1::text[], $2::bigint[], $3::text[], $4::text[], $5::bigint[], \
     $6::text[], $7::boolean[], $8::bigint[]) \
     ON CONFLICT (lineage_designation) DO UPDATE SET lineage_id = EXCLUDED.lineage_id, \
     status = EXCLUDED.status, class = EXCLUDED.class, \
     trashed_at_night = EXCLUDED.trashed_at_night, trash_reason = EXCLUDED.trash_reason, \
     reactivated = EXCLUDED.reactivated, reactivated_at_night = EXCLUDED.reactivated_at_night";

/// Completion of applied commands still pending, one array per column.
const RECORD_OUTCOMES: &str = "UPDATE lineage_admin_commands AS c \
     SET outcome = u.outcome, applied_at_night = u.night, recorded_at = now() \
     FROM unnest($1::bigint[], $2::text[], $3::bigint[]) AS u (id, outcome, night) \
     WHERE c.id = u.id AND c.outcome IS NULL";

/// What the `lineage_status` row of a lineage is built from: one per live
/// branch, one per trashed lineage ([`lineage_facts`]). Plain values, so the
/// aggregation ([`build_lineage_status_rows`]) is tested without Kalman
/// banks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineageFacts<'a> {
    /// The lineage's designation.
    pub designation: &'a str,
    /// Its engine id.
    pub lineage_id: u64,
    /// Class of this branch (see
    /// [`classify_branch`]).
    pub class: LineageClass,
    /// When and why it went to the trash, for a trashed lineage.
    pub trash: Option<(LifecycleMark, StaleReason)>,
    /// Its last reactivation, if any.
    pub reactivated_at: Option<LifecycleMark>,
}

/// The [`LineageFacts`] of every branch the trajectory tables hold for
/// `collection` (see
/// [`BranchCollection::published_branches`]): each live branch, then each
/// trashed lineage.
///
/// # Arguments
/// * `collection` – The engine's state.
/// * `config` – The class thresholds.
pub fn lineage_facts<'c>(
    collection: &'c BranchCollection,
    config: &LifecycleConfig,
) -> Vec<LineageFacts<'c>> {
    let live = collection.branches.iter().map(|branch| LineageFacts {
        designation: branch.lineage_designation.as_str(),
        lineage_id: branch.lineage_id,
        class: classify_branch(branch, config),
        trash: None,
        reactivated_at: branch.reactivated_at,
    });
    let trashed = collection.trashed.iter().map(|trashed| LineageFacts {
        designation: trashed.branch.lineage_designation.as_str(),
        lineage_id: trashed.branch.lineage_id,
        class: classify_branch(&trashed.branch, config),
        trash: Some((trashed.trashed_at, trashed.reason)),
        reactivated_at: trashed.branch.reactivated_at,
    });
    live.chain(trashed).collect()
}

/// One `lineage_status` row per designation among `facts`.
///
/// Facts of the same designation are merged (several branches of one
/// lineage; or, defensively, two lineages sharing a designation, which the
/// primary key forbids):
///
/// * `lineage_id`: the smallest;
/// * `class`: the highest (the evidence of the best-supported branch);
/// * `status`: `active` if any fact is live, `trashed` otherwise — with the
///   latest trashing's night and reason;
/// * `reactivated`: whether any fact was, with the latest reactivation's
///   night.
///
/// # Returns
/// The rows, ordered by designation.
pub fn build_lineage_status_rows<'a>(
    facts: impl IntoIterator<Item = LineageFacts<'a>>,
) -> Vec<LineageStatusRow> {
    let mut merged: BTreeMap<&'a str, LineageFacts<'a>> = BTreeMap::new();
    for fact in facts {
        merged
            .entry(fact.designation)
            .and_modify(|acc| *acc = merge_facts(*acc, fact))
            .or_insert(fact);
    }
    merged.into_values().map(status_row).collect()
}

/// Merge two facts of the same designation (see
/// [`build_lineage_status_rows`]).
fn merge_facts<'a>(a: LineageFacts<'a>, b: LineageFacts<'a>) -> LineageFacts<'a> {
    let trash = match (a.trash, b.trash) {
        (Some(x), Some(y)) => Some(if y.0.step > x.0.step { y } else { x }),
        // A live branch makes the lineage active.
        _ => None,
    };
    LineageFacts {
        designation: a.designation,
        lineage_id: a.lineage_id.min(b.lineage_id),
        class: a.class.max(b.class),
        trash,
        reactivated_at: latest(a.reactivated_at, b.reactivated_at),
    }
}

/// The later of two optional marks.
fn latest(a: Option<LifecycleMark>, b: Option<LifecycleMark>) -> Option<LifecycleMark> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if y.step > x.step { y } else { x }),
        (x, None) => x,
        (None, y) => y,
    }
}

/// The row of one merged fact.
fn status_row(fact: LineageFacts<'_>) -> LineageStatusRow {
    LineageStatusRow {
        lineage_designation: fact.designation.to_string(),
        lineage_id: fact.lineage_id as i64,
        status: if fact.trash.is_some() {
            STATUS_TRASHED
        } else {
            STATUS_ACTIVE
        }
        .to_string(),
        class: fact.class.as_column().to_string(),
        trashed_at_night: fact.trash.and_then(|(mark, _)| night_column(mark)),
        trash_reason: fact.trash.map(|(_, reason)| reason.as_str().to_string()),
        reactivated: fact.reactivated_at.is_some(),
        reactivated_at_night: fact.reactivated_at.and_then(night_column),
    }
}

/// A mark's night as stored (`BIGINT`), `None` when unnamed.
fn night_column(mark: LifecycleMark) -> Option<i64> {
    mark.night_id.map(i64::from)
}

/// The writes that bring `lineage_status` from `db` to `rows` (see
/// [`diff_lineage_status`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct StatusDelta {
    /// Rows absent from the table or different there: inserted or updated.
    pub upserted: Vec<LineageStatusRow>,
    /// Designations in the table absent from `rows`, ascending: deleted.
    pub removed: Vec<String>,
}

/// Compare `lineage_status` (`db`, keyed by designation) with the rows the
/// engine's state gives.
///
/// # Returns
/// The [`StatusDelta`]; `upserted` keeps the order of `rows`.
pub fn diff_lineage_status(
    db: &HashMap<String, LineageStatusRow>,
    rows: Vec<LineageStatusRow>,
) -> StatusDelta {
    let present: HashSet<&str> = rows
        .iter()
        .map(|row| row.lineage_designation.as_str())
        .collect();
    let mut removed: Vec<String> = db
        .keys()
        .filter(|designation| !present.contains(designation.as_str()))
        .cloned()
        .collect();
    removed.sort_unstable();
    let upserted = rows
        .into_iter()
        .filter(|row| db.get(&row.lineage_designation) != Some(row))
        .collect();
    StatusDelta { upserted, removed }
}

/// What a write of the trajectory tables also writes for the lineage
/// lifecycle (see [`write_lifecycle`]).
#[derive(Debug, Default)]
pub struct LifecycleSync {
    /// Every `lineage_status` row of the engine's state, ordered by
    /// designation ([`build_lineage_status_rows`]).
    pub status_rows: Vec<LineageStatusRow>,
    /// Applied commands to record
    /// ([`BranchCollection::pending_command_outcomes`]).
    pub applied_commands: Vec<AppliedCommand>,
}

impl LifecycleSync {
    /// The lifecycle writes of `collection`.
    ///
    /// # Arguments
    /// * `collection` – The engine's state being published.
    /// * `config` – The class thresholds.
    pub fn of(collection: &BranchCollection, config: &LifecycleConfig) -> Self {
        Self {
            status_rows: build_lineage_status_rows(lineage_facts(collection, config)),
            applied_commands: collection.pending_command_outcomes.clone(),
        }
    }
}

/// How [`write_lifecycle`] writes `lineage_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusWrite {
    /// Only the difference with what the table holds (nightly delta).
    Diff,
    /// Every row replaced (full rewrite, reset, `convert`).
    Replace,
}

/// Write `sync` in the transaction of a write of the trajectory tables:
/// `lineage_status` (by difference or replaced, see [`StatusWrite`]), then
/// the outcomes of the applied commands ([`record_command_outcomes`]).
///
/// # Arguments
/// * `client` – The transaction of the write.
/// * `sync` – What to write.
/// * `mode` – How to write `lineage_status`.
///
/// # Errors
/// [`SqlError::Postgres`] on statement failure: the caller's transaction
/// is then dropped with the rest of the write.
pub fn write_lifecycle(
    client: &mut impl GenericClient,
    sync: &LifecycleSync,
    mode: StatusWrite,
) -> Result<(), SqlError> {
    match mode {
        StatusWrite::Diff => {
            let db = read_lineage_status(client)?;
            let delta = diff_lineage_status(&db, sync.status_rows.clone());
            if !delta.removed.is_empty() {
                client.execute(
                    "DELETE FROM lineage_status WHERE lineage_designation = ANY($1)",
                    &[&delta.removed],
                )?;
            }
            upsert_lineage_status(client, &delta.upserted)?;
        }
        StatusWrite::Replace => {
            client.batch_execute("DELETE FROM lineage_status")?;
            upsert_lineage_status(client, &sync.status_rows)?;
        }
    }
    record_command_outcomes(client, &sync.applied_commands)?;
    Ok(())
}

/// Every row of `lineage_status`, keyed by designation.
///
/// # Errors
/// [`SqlError::Postgres`] on query failure.
pub fn read_lineage_status(
    client: &mut impl GenericClient,
) -> Result<HashMap<String, LineageStatusRow>, SqlError> {
    Ok(client
        .query(&format!("SELECT {STATUS_COLUMNS} FROM lineage_status"), &[])?
        .iter()
        .map(|row| {
            let status = LineageStatusRow {
                lineage_designation: row.get(0),
                lineage_id: row.get(1),
                status: row.get(2),
                class: row.get(3),
                trashed_at_night: row.get(4),
                trash_reason: row.get(5),
                reactivated: row.get(6),
                reactivated_at_night: row.get(7),
            };
            (status.lineage_designation.clone(), status)
        })
        .collect())
}

/// Insert or update `rows` in `lineage_status`, in one statement.
fn upsert_lineage_status(
    client: &mut impl GenericClient,
    rows: &[LineageStatusRow],
) -> Result<(), SqlError> {
    if rows.is_empty() {
        return Ok(());
    }
    let column = |f: fn(&LineageStatusRow) -> String| rows.iter().map(f).collect::<Vec<_>>();
    let designations = column(|r| r.lineage_designation.clone());
    let statuses = column(|r| r.status.clone());
    let classes = column(|r| r.class.clone());
    let lineage_ids: Vec<i64> = rows.iter().map(|r| r.lineage_id).collect();
    let trashed_at: Vec<Option<i64>> = rows.iter().map(|r| r.trashed_at_night).collect();
    let reasons: Vec<Option<String>> = rows.iter().map(|r| r.trash_reason.clone()).collect();
    let reactivated: Vec<bool> = rows.iter().map(|r| r.reactivated).collect();
    let reactivated_at: Vec<Option<i64>> = rows.iter().map(|r| r.reactivated_at_night).collect();
    client.execute(
        UPSERT_STATUS,
        &[
            &designations,
            &lineage_ids,
            &statuses,
            &classes,
            &trashed_at,
            &reasons,
            &reactivated,
            &reactivated_at,
        ],
    )?;
    Ok(())
}

/// The pending admin commands (no outcome yet), in the order they were
/// queued.
///
/// # Errors
/// [`SqlError::Postgres`] on query failure.
pub fn fetch_pending_commands(
    client: &mut impl GenericClient,
) -> Result<Vec<AdminCommand>, SqlError> {
    Ok(client
        .query(
            "SELECT id, lineage_designation, action FROM lineage_admin_commands \
             WHERE outcome IS NULL ORDER BY id",
            &[],
        )?
        .iter()
        .filter_map(|row| {
            // The table's CHECK constraint makes an unknown action impossible.
            AdminAction::parse(row.get(2)).map(|action| AdminCommand {
                id: row.get(0),
                lineage_designation: BranchId(row.get(1)),
                action,
            })
        })
        .collect())
}

/// Record the outcomes of `applied` commands still pending; a command
/// already recorded is left as it is, so recording twice is harmless.
///
/// # Returns
/// The number of commands recorded now.
///
/// # Errors
/// [`SqlError::Postgres`] on statement failure.
pub fn record_command_outcomes(
    client: &mut impl GenericClient,
    applied: &[AppliedCommand],
) -> Result<u64, SqlError> {
    if applied.is_empty() {
        return Ok(0);
    }
    let ids: Vec<i64> = applied.iter().map(|a| a.command_id).collect();
    let outcomes: Vec<&str> = applied.iter().map(|a| a.outcome.as_str()).collect();
    let nights: Vec<Option<i64>> = applied.iter().map(|a| night_column(a.applied_at)).collect();
    Ok(client.execute(RECORD_OUTCOMES, &[&ids, &outcomes, &nights])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(step: usize, night: u32) -> LifecycleMark {
        LifecycleMark {
            step,
            night_id: Some(night),
        }
    }

    fn live(designation: &str, lineage_id: u64, class: LineageClass) -> LineageFacts<'_> {
        LineageFacts {
            designation,
            lineage_id,
            class,
            trash: None,
            reactivated_at: None,
        }
    }

    fn trashed(designation: &str, lineage_id: u64, at: LifecycleMark) -> LineageFacts<'_> {
        LineageFacts {
            trash: Some((at, StaleReason::HardAge)),
            ..live(designation, lineage_id, LineageClass::Protected)
        }
    }

    #[test]
    fn a_lineage_takes_the_highest_class_of_its_branches() {
        let rows = build_lineage_status_rows([
            live("B", 2, LineageClass::Seed),
            live("A", 1, LineageClass::Young),
            live("A", 1, LineageClass::Protected),
        ]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].lineage_designation, "A", "ordered by designation");
        assert_eq!(rows[0].class, "protected");
        assert_eq!(rows[0].status, STATUS_ACTIVE);
        assert_eq!(rows[1].class, "seed");
    }

    #[test]
    fn a_trashed_lineage_carries_its_night_and_reason() {
        let rows = build_lineage_status_rows([trashed("A", 1, mark(4, 60_100))]);
        assert_eq!(
            rows,
            [LineageStatusRow {
                lineage_designation: "A".to_string(),
                lineage_id: 1,
                status: STATUS_TRASHED.to_string(),
                class: "protected".to_string(),
                trashed_at_night: Some(60_100),
                trash_reason: Some("stale_hard_age".to_string()),
                reactivated: false,
                reactivated_at_night: None,
            }]
        );
    }

    #[test]
    fn a_reactivated_lineage_is_active_with_its_reactivation_night() {
        let rows = build_lineage_status_rows([LineageFacts {
            reactivated_at: Some(mark(6, 60_102)),
            ..live("A", 1, LineageClass::Protected)
        }]);
        assert_eq!(rows[0].status, STATUS_ACTIVE);
        assert!(rows[0].reactivated);
        assert_eq!(rows[0].reactivated_at_night, Some(60_102));
        assert_eq!(rows[0].trash_reason, None);
    }

    #[test]
    fn an_unnamed_night_is_stored_as_null() {
        let at = LifecycleMark {
            step: 4,
            night_id: None,
        };
        let rows = build_lineage_status_rows([trashed("A", 1, at)]);
        assert_eq!(rows[0].trashed_at_night, None);
        assert_eq!(rows[0].status, STATUS_TRASHED);
    }

    #[test]
    fn a_shared_designation_is_merged_live_first() {
        let rows = build_lineage_status_rows([
            trashed("A", 7, mark(4, 60_100)),
            live("A", 3, LineageClass::Young),
        ]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].status, STATUS_ACTIVE);
        assert_eq!(rows[0].lineage_id, 3);
        assert_eq!(rows[0].class, "protected");
        assert_eq!(rows[0].trashed_at_night, None);
    }

    #[test]
    fn two_trashings_keep_the_latest() {
        let rows = build_lineage_status_rows([
            trashed("A", 1, mark(4, 60_100)),
            trashed("A", 1, mark(9, 60_105)),
        ]);
        assert_eq!(rows[0].trashed_at_night, Some(60_105));
    }

    fn table(rows: &[LineageStatusRow]) -> HashMap<String, LineageStatusRow> {
        rows.iter()
            .map(|row| (row.lineage_designation.clone(), row.clone()))
            .collect()
    }

    #[test]
    fn an_unchanged_table_gives_an_empty_delta() {
        let rows = build_lineage_status_rows([
            live("A", 1, LineageClass::Young),
            trashed("B", 2, mark(4, 60_100)),
        ]);
        assert_eq!(
            diff_lineage_status(&table(&rows), rows),
            StatusDelta::default()
        );
    }

    #[test]
    fn the_delta_upserts_changes_and_removes_gone_lineages() {
        let before = build_lineage_status_rows([
            live("A", 1, LineageClass::Young),
            live("B", 2, LineageClass::Protected),
            live("C", 3, LineageClass::Seed),
        ]);
        let after = build_lineage_status_rows([
            live("A", 1, LineageClass::Protected),
            trashed("B", 2, mark(4, 60_100)),
            live("D", 4, LineageClass::Seed),
        ]);
        let delta = diff_lineage_status(&table(&before), after.clone());
        assert_eq!(delta.upserted, after, "A promoted, B trashed, D new");
        assert_eq!(delta.removed, ["C"]);
    }

    #[test]
    fn an_empty_table_gets_every_row() {
        let rows = build_lineage_status_rows([live("A", 1, LineageClass::Seed)]);
        let delta = diff_lineage_status(&HashMap::new(), rows.clone());
        assert_eq!(delta.upserted, rows);
        assert!(delta.removed.is_empty());
    }
}
