//! SQL text reading the lineage trash and queuing the admin commands that
//! act on it ([`crate::lifecycle`]): the explorer's trash view, the
//! lifecycle banner of a lineage page, and its admin actions.
//!
//! The explorer never writes `lineage_status`: the streaming pipeline
//! mirrors the engine there. An admin only queues a command in
//! `lineage_admin_commands` ([`ENQUEUE_COMMANDS_QUERY`]); the pipeline applies
//! it when it opens the next night and writes its outcome with that night's
//! sync.
//!
//! Every query reads through an index: the partial index of the trash
//! (`idx_lineage_status_trashed`), a primary key, the pending-command index
//! (`idx_lineage_admin_commands_pending`) or the per-lineage command index
//! (`idx_lineage_admin_commands_lineage`).

/// The number of lineages in the trash. No bind.
///
/// Columns: `n_trashed BIGINT`.
pub const TRASH_COUNT_QUERY: &str =
    "SELECT count(*) AS n_trashed FROM lineage_status WHERE status = 'trashed'";

/// One page of the trash, most recently trashed first (`NULL` nights, from
/// nights advanced without a name, last), then by designation: keyset
/// pagination on `(trashed_at_night, lineage_designation)`.
///
/// Bind `$1 = has_cursor BOOLEAN` (`false` for the first page),
/// `$2 = cursor night BIGINT` (`trashed_at_night` of the last row of the
/// previous page, may be `NULL`), `$3 = cursor designation TEXT`,
/// `$4 = limit`.
///
/// Columns: `lineage_designation TEXT`, `lineage_id BIGINT`, `class TEXT`,
/// `trashed_at_night BIGINT`, `trash_reason TEXT`, `reactivated BOOLEAN`,
/// `reactivated_at_night BIGINT`, then the best branch's figures from
/// `lineage_overview` (`NULL` only if a writer skipped it):
/// `cumulative_llr DOUBLE PRECISION`, `n_real_updates BIGINT`,
/// `n_nights BIGINT`, `arc_length_days DOUBLE PRECISION`,
/// `n_observations BIGINT`.
pub const TRASHED_LINEAGES_QUERY: &str = "
    SELECT s.lineage_designation, s.lineage_id, s.class, s.trashed_at_night, s.trash_reason,
           s.reactivated, s.reactivated_at_night,
           o.cumulative_llr, o.n_real_updates, o.n_nights, o.arc_length_days, o.n_observations
    FROM lineage_status s
    LEFT JOIN lineage_overview o ON o.lineage_designation = s.lineage_designation
    WHERE s.status = 'trashed'
      AND (NOT $1
           OR ($2::bigint IS NOT NULL
               AND (s.trashed_at_night < $2
                    OR (s.trashed_at_night = $2 AND s.lineage_designation > $3)
                    OR s.trashed_at_night IS NULL))
           OR ($2::bigint IS NULL
               AND s.trashed_at_night IS NULL
               AND s.lineage_designation > $3))
    ORDER BY s.trashed_at_night DESC NULLS LAST, s.lineage_designation
    LIMIT $4
";

/// The lifecycle of one lineage: its `lineage_status` row, and the last
/// command that archived it from the trash. A lineage page shows the first
/// while the lineage is in the trajectory tables, the second once it left
/// them.
///
/// Bind `$1 = lineage_designation`.
///
/// Columns, one row always: `status TEXT`, `class TEXT`,
/// `trashed_at_night BIGINT`, `trash_reason TEXT`, `reactivated BOOLEAN`,
/// `reactivated_at_night BIGINT` (all `NULL` without a `lineage_status`
/// row), `deleted_by_command BIGINT`, `deleted_at_night BIGINT` (`NULL`
/// when no command archived it).
pub const LINEAGE_LIFECYCLE_QUERY: &str = "
    SELECT s.status, s.class, s.trashed_at_night, s.trash_reason, s.reactivated,
           s.reactivated_at_night,
           d.id AS deleted_by_command, d.applied_at_night AS deleted_at_night
    FROM (SELECT $1::text AS designation) q
    LEFT JOIN lineage_status s ON s.lineage_designation = q.designation
    LEFT JOIN LATERAL (
        SELECT c.id, c.applied_at_night
        FROM lineage_admin_commands c
        WHERE c.lineage_designation = q.designation AND c.outcome = 'deleted'
        ORDER BY c.id DESC
        LIMIT 1
    ) d ON true
";

/// Queues admin commands, one per designation, and tells what became of
/// each one.
///
/// A command is inserted only for a lineage currently in the trash, and
/// only when the lineage has no pending command yet
/// (`idx_lineage_admin_commands_one_pending`, migration V6): a concurrent
/// queuing by another admin is skipped rather than failing.
///
/// Bind `$1 = designations TEXT[]`, `$2 = actions TEXT[]` (same length,
/// `AdminAction::as_str`), `$3 = note TEXT` (may be `NULL`). The
/// designations must be distinct.
///
/// Columns, one row per input designation: `lineage_designation TEXT`,
/// `command_id BIGINT` (`NULL` when nothing was inserted),
/// `in_trash BOOLEAN` (whether the lineage is in the trash).
pub const ENQUEUE_COMMANDS_QUERY: &str = "
    WITH input AS (
        SELECT * FROM unnest($1::text[], $2::text[]) AS u(lineage_designation, action)
    ),
    inserted AS (
        INSERT INTO lineage_admin_commands (lineage_designation, action, note)
        SELECT i.lineage_designation, i.action, $3::text
        FROM input i
        JOIN lineage_status s
          ON s.lineage_designation = i.lineage_designation AND s.status = 'trashed'
        ON CONFLICT (lineage_designation) WHERE outcome IS NULL DO NOTHING
        RETURNING id, lineage_designation
    )
    SELECT i.lineage_designation,
           ins.id AS command_id,
           COALESCE(s.status = 'trashed', false) AS in_trash
    FROM input i
    LEFT JOIN inserted ins ON ins.lineage_designation = i.lineage_designation
    LEFT JOIN lineage_status s ON s.lineage_designation = i.lineage_designation
";

/// The columns every command listing reads, shared by
/// [`PENDING_COMMANDS_QUERY`], [`COMMAND_HISTORY_QUERY`] and
/// [`LINEAGE_COMMANDS_QUERY`]. The timestamps come formatted in UTC
/// (`YYYY-MM-DD HH24:MI`), so that readers need no date type.
macro_rules! command_columns {
    () => {
        "id, lineage_designation, action, note, \
         to_char(requested_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS requested_at, \
         outcome, applied_at_night, \
         to_char(recorded_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS recorded_at"
    };
}

/// The pending commands, oldest first: those the pipeline applies when it
/// opens the next night.
///
/// Bind `$1 = limit`.
///
/// Columns: `id BIGINT`, `lineage_designation TEXT`, `action TEXT`,
/// `note TEXT`, `requested_at TEXT`, `outcome TEXT` (`NULL`),
/// `applied_at_night BIGINT` (`NULL`), `recorded_at TEXT` (`NULL`).
pub const PENDING_COMMANDS_QUERY: &str = concat!(
    "SELECT ",
    command_columns!(),
    " FROM lineage_admin_commands WHERE outcome IS NULL ORDER BY id LIMIT $1"
);

/// One page of the applied commands, newest first: keyset pagination on
/// the primary key.
///
/// Bind `$1 = before_id` (the last id of the previous page,
/// `i64::MAX` for the first page), `$2 = limit`.
///
/// Columns: as [`PENDING_COMMANDS_QUERY`], `outcome` and `recorded_at` set.
pub const COMMAND_HISTORY_QUERY: &str = concat!(
    "SELECT ",
    command_columns!(),
    " FROM lineage_admin_commands WHERE outcome IS NOT NULL AND id < $1 \
     ORDER BY id DESC LIMIT $2"
);

/// Every command on one lineage, pending or applied, newest first.
///
/// Bind `$1 = lineage_designation`, `$2 = limit`.
///
/// Columns: as [`PENDING_COMMANDS_QUERY`].
pub const LINEAGE_COMMANDS_QUERY: &str = concat!(
    "SELECT ",
    command_columns!(),
    " FROM lineage_admin_commands WHERE lineage_designation = $1 ORDER BY id DESC LIMIT $2"
);
