//! What the trash view and the lineage page read about the lineage
//! lifecycle, and the admin server functions that queue commands: the
//! types crossing the `#[server]` boundary and the server functions
//! filling them.
//!
//! Every server function runs a query of
//! [`fink_fat_sql::queries::lifecycle`] directly against Postgres.
//!
//! Public: [`list_trashed_lineages`], [`get_lineage_lifecycle`] (the state
//! of the trash). Admin only: [`enqueue_lineage_commands`],
//! [`list_pending_commands`], [`list_command_history`],
//! [`list_lineage_commands`] (the operations on it). The admin ones are
//! separate functions rather than fields of the public answers, so a public
//! answer never carries a command.

use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

pub use fink_fat_types::{CommandOutcome, LineageClass, StaleReason};

use super::requests::{AdminAction, EnqueueReport};

/// Lineages per page of the trash.
pub const TRASH_PAGE: i64 = 50;

/// Commands per page of the history.
pub const COMMAND_HISTORY_PAGE: i64 = 50;

/// Largest page the paginated server functions serve, whatever the caller
/// asks.
#[cfg(any(feature = "server", test))]
const MAX_PAGE: i64 = 200;

/// Most pending commands listed at once. Commands are applied every night,
/// so the queue stays far below this.
#[cfg(feature = "server")]
const MAX_PENDING: i64 = 1000;

/// Most commands listed for one lineage.
#[cfg(feature = "server")]
const MAX_LINEAGE_COMMANDS: i64 = 50;

/// The best branch's figures of a lineage (`lineage_overview`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LineageFigures {
    pub cumulative_llr: f64,
    pub n_real_updates: i64,
    pub n_nights: i64,
    pub arc_length_days: f64,
    pub n_observations: i64,
}

/// One lineage of the trash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrashedLineage {
    pub lineage_designation: String,
    /// Engine id of the lineage.
    pub lineage_id: i64,
    pub class: LineageClass,
    /// Night it went to the trash; `None` when the night had no name.
    pub trashed_at_night: Option<i64>,
    /// Why the engine judged it stale; `None` for a value this version
    /// cannot read.
    pub reason: Option<StaleReason>,
    /// When it was last reactivated, if ever.
    pub reactivation: Option<Reactivation>,
    /// `None` only if a writer skipped `lineage_overview`.
    pub figures: Option<LineageFigures>,
}

/// An admin reactivation of a lineage out of the trash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reactivation {
    /// Night of the last reactivation; `None` when the night had no name.
    pub night: Option<i64>,
}

impl Reactivation {
    /// Reads `lineage_status.reactivated` and `.reactivated_at_night`.
    pub fn from_columns(reactivated: bool, night: Option<i64>) -> Option<Self> {
        reactivated.then_some(Self { night })
    }
}

/// Where a page of the trash starts: the sort key of the last lineage of
/// the previous page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrashCursor {
    pub trashed_at_night: Option<i64>,
    pub lineage_designation: String,
}

/// One page of the trash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrashPage {
    pub lineages: Vec<TrashedLineage>,
    /// The cursor of the next page, `None` on the last page.
    pub next: Option<TrashCursor>,
    /// Lineages in the trash, all pages included.
    pub total: i64,
}

/// Where a lineage stands in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineageLifecycle {
    /// Tracked by the engine.
    Tracked {
        class: LineageClass,
        reactivation: Option<Reactivation>,
    },
    /// In the trash.
    Trashed {
        class: LineageClass,
        since_night: Option<i64>,
        reason: Option<StaleReason>,
        reactivation: Option<Reactivation>,
    },
    /// Archived from the trash by an admin command; no longer in the
    /// trajectory tables.
    Archived {
        command_id: i64,
        /// Night at whose opening the command was applied.
        night: Option<i64>,
    },
    /// Neither in the trajectory tables nor archived by a command: unknown,
    /// or dropped by the tracker (seeds and young lineages).
    Unknown,
}

impl LineageLifecycle {
    /// Reads the row of
    /// [`fink_fat_sql::queries::lifecycle::LINEAGE_LIFECYCLE_QUERY`].
    ///
    /// # Arguments
    /// * `status`, `class`, `trashed_at_night`, `trash_reason`,
    ///   `reactivated`, `reactivated_at_night` — the `lineage_status`
    ///   columns, all `None` without a row.
    /// * `deleted` — the id and night of the last command that archived the
    ///   lineage, `None` when none did.
    ///
    /// # Return
    /// The `lineage_status` row when there is one (a lineage archived then
    /// seeded again under the same designation is tracked); else
    /// [`Self::Archived`] when a command archived it; else
    /// [`Self::Unknown`], also for a class or status this version cannot
    /// read.
    #[allow(clippy::too_many_arguments, reason = "one argument per column")]
    pub fn from_columns(
        status: Option<&str>,
        class: Option<&str>,
        trashed_at_night: Option<i64>,
        trash_reason: Option<&str>,
        reactivated: Option<bool>,
        reactivated_at_night: Option<i64>,
        deleted: Option<(i64, Option<i64>)>,
    ) -> Self {
        let reactivation =
            Reactivation::from_columns(reactivated.unwrap_or(false), reactivated_at_night);
        match (status, class.and_then(LineageClass::from_column)) {
            (Some("active"), Some(class)) => Self::Tracked {
                class,
                reactivation,
            },
            (Some("trashed"), Some(class)) => Self::Trashed {
                class,
                since_night: trashed_at_night,
                reason: trash_reason.and_then(StaleReason::parse),
                reactivation,
            },
            (None, _) => match deleted {
                Some((command_id, night)) => Self::Archived { command_id, night },
                None => Self::Unknown,
            },
            _ => Self::Unknown,
        }
    }
}

/// One admin command, pending or applied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminCommandView {
    pub id: i64,
    pub lineage_designation: String,
    pub action: AdminAction,
    pub note: Option<String>,
    /// `YYYY-MM-DD HH:MM` (UTC).
    pub requested_at: String,
    /// `None` while pending; also for a value this version cannot read.
    pub outcome: Option<CommandOutcome>,
    /// Night at whose opening it was applied.
    pub applied_at_night: Option<i64>,
    /// When its outcome was written, `YYYY-MM-DD HH:MM` (UTC).
    pub recorded_at: Option<String>,
}

impl AdminCommandView {
    /// Whether the pipeline has not applied the command yet (or has not
    /// synced the night that applied it).
    pub fn is_pending(&self) -> bool {
        self.recorded_at.is_none()
    }
}

/// One page of the command history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandPage {
    pub commands: Vec<AdminCommandView>,
    /// The cursor of the next page (`before_id`), `None` on the last page.
    pub next_before: Option<i64>,
}

/// A row of [`fink_fat_sql::queries::lifecycle::TRASHED_LINEAGES_QUERY`].
#[cfg(feature = "server")]
#[derive(sqlx::FromRow)]
pub(super) struct TrashedLineageRow {
    lineage_designation: String,
    lineage_id: i64,
    class: String,
    trashed_at_night: Option<i64>,
    trash_reason: Option<String>,
    reactivated: bool,
    reactivated_at_night: Option<i64>,
    cumulative_llr: Option<f64>,
    n_real_updates: Option<i64>,
    n_nights: Option<i64>,
    arc_length_days: Option<f64>,
    n_observations: Option<i64>,
}

#[cfg(feature = "server")]
impl From<TrashedLineageRow> for TrashedLineage {
    fn from(row: TrashedLineageRow) -> Self {
        let figures = match (
            row.cumulative_llr,
            row.n_real_updates,
            row.n_nights,
            row.arc_length_days,
            row.n_observations,
        ) {
            (
                Some(cumulative_llr),
                Some(n_real_updates),
                Some(n_nights),
                Some(arc_length_days),
                Some(n_observations),
            ) => Some(LineageFigures {
                cumulative_llr,
                n_real_updates,
                n_nights,
                arc_length_days,
                n_observations,
            }),
            _ => None,
        };
        Self {
            // A trashed lineage is protected; a value this version cannot
            // read is shown as such rather than dropped.
            class: LineageClass::from_column(&row.class).unwrap_or(LineageClass::Protected),
            reason: row.trash_reason.as_deref().and_then(StaleReason::parse),
            reactivation: Reactivation::from_columns(row.reactivated, row.reactivated_at_night),
            lineage_designation: row.lineage_designation,
            lineage_id: row.lineage_id,
            trashed_at_night: row.trashed_at_night,
            figures,
        }
    }
}

/// A row of the command listings of [`fink_fat_sql::queries::lifecycle`].
#[cfg(feature = "server")]
#[derive(sqlx::FromRow)]
pub(super) struct CommandRow {
    id: i64,
    lineage_designation: String,
    action: String,
    note: Option<String>,
    requested_at: String,
    outcome: Option<String>,
    applied_at_night: Option<i64>,
    recorded_at: Option<String>,
}

#[cfg(feature = "server")]
impl CommandRow {
    /// The command, `None` for an action this version cannot read (no
    /// fink-fat version writes one: the column has a `CHECK`).
    pub(super) fn into_view(self) -> Option<AdminCommandView> {
        Some(AdminCommandView {
            action: AdminAction::parse(&self.action)?,
            outcome: self.outcome.as_deref().and_then(CommandOutcome::parse),
            id: self.id,
            lineage_designation: self.lineage_designation,
            note: self.note,
            requested_at: self.requested_at,
            applied_at_night: self.applied_at_night,
            recorded_at: self.recorded_at,
        })
    }
}

/// Runs a command listing and keeps the commands this version can read.
#[cfg(feature = "server")]
async fn fetch_commands<'q>(
    query: sqlx::query::QueryAs<'q, sqlx::Postgres, CommandRow, sqlx::postgres::PgArguments>,
) -> Result<Vec<AdminCommandView>, ServerFnError> {
    let rows = query
        .fetch_all(crate::get_pool().await)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))?;
    Ok(rows.into_iter().filter_map(CommandRow::into_view).collect())
}

/// The page size a caller asked for, within `1..=MAX_PAGE`.
#[cfg(any(feature = "server", test))]
fn clamp_page(limit: i64) -> i64 {
    limit.clamp(1, MAX_PAGE)
}

/// One page of the trash, most recently trashed first.
///
/// # Arguments
/// * `cursor` — the `next` of the previous page, `None` for the first page.
/// * `limit` — page size, clamped to `1..=200`.
///
/// # Errors
/// Database errors.
#[server]
pub async fn list_trashed_lineages(
    cursor: Option<TrashCursor>,
    limit: i64,
) -> Result<TrashPage, ServerFnError> {
    use fink_fat_sql::queries::lifecycle::{TRASHED_LINEAGES_QUERY, TRASH_COUNT_QUERY};

    let pool = crate::get_pool().await;
    let limit = clamp_page(limit);
    let (night, designation) = match &cursor {
        Some(cursor) => (cursor.trashed_at_night, cursor.lineage_designation.as_str()),
        None => (None, ""),
    };
    let rows: Vec<TrashedLineageRow> = sqlx::query_as(TRASHED_LINEAGES_QUERY)
        .bind(cursor.is_some())
        .bind(night)
        .bind(designation)
        .bind(limit + 1)
        .fetch_all(pool)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))?;
    let total: i64 = sqlx::query_scalar(TRASH_COUNT_QUERY)
        .fetch_one(pool)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))?;

    let lineages = rows.into_iter().map(TrashedLineage::from).collect();
    let (lineages, next) = crate::keyset::split_page(lineages, limit as usize, |row| TrashCursor {
        trashed_at_night: row.trashed_at_night,
        lineage_designation: row.lineage_designation.clone(),
    });
    Ok(TrashPage {
        lineages,
        next,
        total,
    })
}

/// Where a lineage stands in its lifecycle (see [`LineageLifecycle`]).
///
/// # Errors
/// Database errors.
#[server]
pub async fn get_lineage_lifecycle(
    lineage_designation: String,
) -> Result<LineageLifecycle, ServerFnError> {
    #[derive(sqlx::FromRow)]
    struct Row {
        status: Option<String>,
        class: Option<String>,
        trashed_at_night: Option<i64>,
        trash_reason: Option<String>,
        reactivated: Option<bool>,
        reactivated_at_night: Option<i64>,
        deleted_by_command: Option<i64>,
        deleted_at_night: Option<i64>,
    }

    let row: Row = sqlx::query_as(fink_fat_sql::queries::lifecycle::LINEAGE_LIFECYCLE_QUERY)
        .bind(&lineage_designation)
        .fetch_one(crate::get_pool().await)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))?;
    Ok(LineageLifecycle::from_columns(
        row.status.as_deref(),
        row.class.as_deref(),
        row.trashed_at_night,
        row.trash_reason.as_deref(),
        row.reactivated,
        row.reactivated_at_night,
        row.deleted_by_command
            .map(|command_id| (command_id, row.deleted_at_night)),
    ))
}

/// Queues admin commands on trashed lineages. Admin only.
///
/// A lineage gets a command only if it is in the trash and has no pending
/// command; the pipeline applies it when it opens the next night.
///
/// # Arguments
/// * `commands` — the lineages and what to do with each one (see
///   [`super::requests::validate_request`]).
/// * `note` — why, kept with every command; blank means none.
///
/// # Return
/// What became of each lineage, in request order.
///
/// # Errors
/// HTTP 403 on the public instance, HTTP 400 for an invalid request,
/// database errors.
#[server]
pub async fn enqueue_lineage_commands(
    commands: Vec<(String, AdminAction)>,
    note: Option<String>,
) -> Result<EnqueueReport, ServerFnError> {
    crate::access::require_admin()?;
    use super::requests::validate_request;

    let request = validate_request(&commands, note.as_deref()).map_err(|error| {
        ServerFnError::ServerError {
            message: error.to_string(),
            code: 400,
            details: None,
        }
    })?;
    let actions: Vec<&str> = request.actions.iter().map(|a| a.as_str()).collect();
    let rows: Vec<(String, Option<i64>, bool)> =
        sqlx::query_as(fink_fat_sql::queries::lifecycle::ENQUEUE_COMMANDS_QUERY)
            .bind(&request.designations)
            .bind(&actions)
            .bind(&request.note)
            .fetch_all(crate::get_pool().await)
            .await
            .map_err(|e| ServerFnError::new(e.to_string()))?;
    Ok(EnqueueReport::in_request_order(&request.designations, rows))
}

/// The pending commands, oldest first. Admin only.
///
/// # Errors
/// HTTP 403 on the public instance, database errors.
#[server]
pub async fn list_pending_commands() -> Result<Vec<AdminCommandView>, ServerFnError> {
    crate::access::require_admin()?;
    fetch_commands(
        sqlx::query_as(fink_fat_sql::queries::lifecycle::PENDING_COMMANDS_QUERY).bind(MAX_PENDING),
    )
    .await
}

/// One page of the applied commands, newest first. Admin only.
///
/// # Arguments
/// * `before_id` — the `next_before` of the previous page, `None` for the
///   first page.
/// * `limit` — page size, clamped to `1..=200`.
///
/// # Errors
/// HTTP 403 on the public instance, database errors.
#[server]
pub async fn list_command_history(
    before_id: Option<i64>,
    limit: i64,
) -> Result<CommandPage, ServerFnError> {
    crate::access::require_admin()?;
    let limit = clamp_page(limit);
    let commands = fetch_commands(
        sqlx::query_as(fink_fat_sql::queries::lifecycle::COMMAND_HISTORY_QUERY)
            .bind(before_id.unwrap_or(i64::MAX))
            .bind(limit + 1),
    )
    .await?;
    let (commands, next_before) =
        crate::keyset::split_page(commands, limit as usize, |command| command.id);
    Ok(CommandPage {
        commands,
        next_before,
    })
}

/// Every command on one lineage, pending or applied, newest first (at most
/// 50). Admin only.
///
/// # Errors
/// HTTP 403 on the public instance, database errors.
#[server]
pub async fn list_lineage_commands(
    lineage_designation: String,
) -> Result<Vec<AdminCommandView>, ServerFnError> {
    crate::access::require_admin()?;
    fetch_commands(
        sqlx::query_as(fink_fat_sql::queries::lifecycle::LINEAGE_COMMANDS_QUERY)
            .bind(lineage_designation)
            .bind(MAX_LINEAGE_COMMANDS),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_of_a_tracked_lineage() {
        assert_eq!(
            LineageLifecycle::from_columns(
                Some("active"),
                Some("protected"),
                None,
                None,
                Some(true),
                Some(61_000),
                None
            ),
            LineageLifecycle::Tracked {
                class: LineageClass::Protected,
                reactivation: Some(Reactivation {
                    night: Some(61_000)
                }),
            }
        );
    }

    #[test]
    fn lifecycle_of_a_trashed_lineage() {
        assert_eq!(
            LineageLifecycle::from_columns(
                Some("trashed"),
                Some("protected"),
                Some(61_002),
                Some("stale_hard_age"),
                Some(false),
                None,
                None
            ),
            LineageLifecycle::Trashed {
                class: LineageClass::Protected,
                since_night: Some(61_002),
                reason: Some(StaleReason::HardAge),
                reactivation: None,
            }
        );
    }

    #[test]
    fn lifecycle_without_a_status_row() {
        let archived = LineageLifecycle::from_columns(
            None,
            None,
            None,
            None,
            None,
            None,
            Some((12, Some(61_003))),
        );
        assert_eq!(
            archived,
            LineageLifecycle::Archived {
                command_id: 12,
                night: Some(61_003)
            }
        );
        assert_eq!(
            LineageLifecycle::from_columns(None, None, None, None, None, None, None),
            LineageLifecycle::Unknown
        );
    }

    #[test]
    fn a_status_row_wins_over_an_old_archive() {
        let lifecycle = LineageLifecycle::from_columns(
            Some("active"),
            Some("young"),
            None,
            None,
            Some(false),
            None,
            Some((3, Some(60_000))),
        );
        assert_eq!(
            lifecycle,
            LineageLifecycle::Tracked {
                class: LineageClass::Young,
                reactivation: None
            }
        );
    }

    #[test]
    fn unreadable_values_give_unknown() {
        assert_eq!(
            LineageLifecycle::from_columns(
                Some("frozen"),
                Some("protected"),
                None,
                None,
                Some(false),
                None,
                None
            ),
            LineageLifecycle::Unknown
        );
    }

    #[test]
    fn page_sizes_are_clamped() {
        assert_eq!(clamp_page(0), 1);
        assert_eq!(clamp_page(50), 50);
        assert_eq!(clamp_page(10_000), MAX_PAGE);
    }

    #[test]
    fn a_command_is_pending_until_recorded() {
        let mut command = AdminCommandView {
            id: 1,
            lineage_designation: "L1".to_string(),
            action: AdminAction::Reactivate,
            note: None,
            requested_at: "2026-12-08 10:00".to_string(),
            outcome: None,
            applied_at_night: None,
            recorded_at: None,
        };
        assert!(command.is_pending());
        command.outcome = Some(CommandOutcome::Reactivated);
        command.recorded_at = Some("2026-12-09 10:00".to_string());
        assert!(!command.is_pending());
    }
}
