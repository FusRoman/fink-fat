//! SQL text reading the per-night history ([`crate::nights`]): the night
//! calendar of the explorer's homepage, its side panel, its list of the
//! latest nights, and the lineages of the latest night that the population
//! views can be restricted to.
//!
//! Every query reads `night_summary` or `night_lineage_updates` through
//! their primary keys, so each one stays a short index scan however many
//! nights the pipeline has published.

/// What the homepage needs before it can draw anything: the last night
/// the trajectory tables were synced to, the last night with a
/// `night_summary` row, and the largest `n_received` of any night (the top
/// of the calendar's color scale). One round-trip, no bind.
///
/// Columns: `last_synced_night BIGINT` (`NULL` after a `convert` or on an
/// empty database), `last_summary_night BIGINT` (`NULL` without any
/// row), `max_received BIGINT` (`0` without any row).
pub const NIGHTS_OVERVIEW_QUERY: &str = "
    SELECT
        (SELECT last_synced_night FROM fink_fat_sync_state) AS last_synced_night,
        (SELECT max(night_id) FROM night_summary) AS last_summary_night,
        (SELECT COALESCE(max(n_received), 0) FROM night_summary)::bigint AS max_received
";

/// The counters a night shows outside its side panel (calendar cell,
/// latest-nights list), shared by [`RECENT_NIGHTS_QUERY`] and
/// [`NIGHT_RANGE_QUERY`].
macro_rules! night_counts_columns {
    () => {
        "night_id, n_received, n_accepted, n_lineages_updated, n_new_lineages, n_trashed"
    };
}

/// The latest nights, newest first.
///
/// Bind `$1 = limit`.
///
/// Columns: `night_id`, `n_received`, `n_accepted`, `n_lineages_updated`,
/// `n_new_lineages`, `n_trashed`, all `BIGINT`.
pub const RECENT_NIGHTS_QUERY: &str = concat!(
    "SELECT ",
    night_counts_columns!(),
    " FROM night_summary ORDER BY night_id DESC LIMIT $1"
);

/// The nights of an inclusive range, oldest first: one calendar month.
///
/// Bind `$1 = first night_id`, `$2 = last night_id`.
///
/// Columns: as [`RECENT_NIGHTS_QUERY`].
pub const NIGHT_RANGE_QUERY: &str = concat!(
    "SELECT ",
    night_counts_columns!(),
    " FROM night_summary WHERE night_id BETWEEN $1 AND $2 ORDER BY night_id"
);

/// Every counter of one night.
///
/// Bind `$1 = night_id`.
///
/// Columns: `night_id`, `n_received`, `n_accepted`,
/// `n_rejected_no_object`, `n_rejected_cut`, `n_rejected_unconvertible`,
/// `n_rejected_duplicate`, `n_late`, `n_visits`, `n_lineages_updated`,
/// `n_new_lineages`, `n_trashed`, `n_reactivated`, all `BIGINT`. At most one
/// row.
pub const NIGHT_SUMMARY_QUERY: &str = "
    SELECT night_id, n_received, n_accepted, n_rejected_no_object, n_rejected_cut,
           n_rejected_unconvertible, n_rejected_duplicate, n_late, n_visits,
           n_lineages_updated, n_new_lineages, n_trashed, n_reactivated
    FROM night_summary
    WHERE night_id = $1
";

/// One page of the lineages a night extended or seeded, by increasing
/// `lineage_id` (keyset pagination on the primary key), with what has
/// become of each one since: its current class and status from
/// `lineage_overview`, both `NULL` once the lineage left the trajectory
/// tables.
///
/// Bind `$1 = night_id`, `$2 = only_new BOOLEAN` (`true` keeps the lineages
/// the night seeded), `$3 = after_lineage_id` (the last id of the previous
/// page, `-1` for the first page), `$4 = limit`.
///
/// Columns: `lineage_id BIGINT`, `lineage_designation TEXT`,
/// `is_new BOOLEAN`, `class TEXT`, `status TEXT`.
pub const NIGHT_LINEAGES_QUERY: &str = "
    SELECT u.lineage_id, u.lineage_designation, u.is_new, o.class, o.status
    FROM night_lineage_updates u
    LEFT JOIN lineage_overview o ON o.lineage_designation = u.lineage_designation
    WHERE u.night_id = $1
      AND (NOT $2 OR u.is_new)
      AND u.lineage_id > $3
    ORDER BY u.lineage_id
    LIMIT $4
";

/// The latest night with a `night_summary` row and the designations of the
/// lineages it extended or seeded: what the population views keep when
/// their "latest night" switch is on. Read by the explorer's in-RAM
/// snapshot, once per build. A primary-key lookup on `night_summary`, then
/// a range of the `night_lineage_updates` primary key.
///
/// No bind.
///
/// Columns: `night_id BIGINT`, `lineage_designation TEXT`. One row per
/// lineage of the night; a single row with a `NULL` designation when the
/// night touched no lineage, and a single all-`NULL` row without any
/// `night_summary` row.
pub const LATEST_NIGHT_LINEAGES_QUERY: &str = "
    SELECT n.night_id, u.lineage_designation
    FROM (SELECT max(night_id) AS night_id FROM night_summary) n
    LEFT JOIN night_lineage_updates u ON u.night_id = n.night_id
";
