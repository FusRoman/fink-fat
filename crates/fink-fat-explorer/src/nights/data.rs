//! What the night calendar reads: the types crossing the `#[server]`
//! boundary and the server functions filling them.
//!
//! Every server function runs one or two of the primary-key queries of
//! [`fink_fat_sql::queries::nights`] directly against Postgres. Nothing
//! here goes through the in-RAM homepage snapshot, which only serves the
//! population plots.

use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

use crate::homepage::lineage_class::LineageClass;

/// How many nights the "Latest nights" list shows.
pub const RECENT_NIGHTS: i64 = 7;

/// Lineages per page of the night panel.
pub const NIGHT_LINEAGES_PAGE: i64 = 25;

/// Largest page [`list_night_lineages`] serves, whatever the caller asks.
#[cfg(any(feature = "server", test))]
const MAX_NIGHT_LINEAGES_PAGE: i64 = 200;

/// The counters of a night shown outside its side panel: a calendar cell,
/// a line of the latest nights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(sqlx::FromRow))]
pub struct NightCounts {
    /// MJD of the night's `dayObs`.
    pub night_id: i64,
    /// Alerts received.
    pub n_received: i64,
    /// Alerts accepted into the night.
    pub n_accepted: i64,
    /// Existing lineages the night extended.
    pub n_lineages_updated: i64,
    /// Lineages the night seeded.
    pub n_new_lineages: i64,
    /// Protected lineages moved to the trash when the night closed.
    pub n_trashed: i64,
}

/// What the homepage loads first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NightsOverview {
    /// Last night the trajectory tables were synced to; `None` after a
    /// batch `convert` or on an empty database.
    pub last_synced_night: Option<i64>,
    /// Largest alert count of any night: the top of the color scale.
    pub max_received: i64,
    /// The latest nights, newest first, at most [`RECENT_NIGHTS`].
    pub recent: Vec<NightCounts>,
}

impl NightsOverview {
    /// The night the page shows when none is asked for: the latest night
    /// with a summary, else the last synced one.
    pub fn default_night(&self) -> Option<i64> {
        self.recent
            .first()
            .map(|night| night.night_id)
            .or(self.last_synced_night)
    }

    /// The night the data is "as of": the last synced night, else the
    /// latest night with a summary.
    pub fn data_as_of(&self) -> Option<i64> {
        self.last_synced_night
            .or_else(|| self.recent.first().map(|night| night.night_id))
    }
}

/// Every counter of one night (`night_summary`, see its column comments
/// for the exact definitions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(sqlx::FromRow))]
pub struct NightSummary {
    pub night_id: i64,
    pub n_received: i64,
    pub n_accepted: i64,
    pub n_rejected_no_object: i64,
    pub n_rejected_cut: i64,
    pub n_rejected_unconvertible: i64,
    pub n_rejected_duplicate: i64,
    pub n_late: i64,
    pub n_visits: i64,
    pub n_lineages_updated: i64,
    pub n_new_lineages: i64,
    pub n_trashed: i64,
    pub n_reactivated: i64,
}

/// What has become of a lineage since the night that touched it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineageFate {
    /// Still tracked, with its current class.
    Active(LineageClass),
    /// In the trash, with its class.
    Trashed(LineageClass),
    /// No longer in the trajectory tables: archived from the trash, or
    /// dropped by the tracker (seeds and young lineages).
    Removed,
}

impl LineageFate {
    /// Reads the `class` and `status` columns of `lineage_overview`, both
    /// `NULL` when the lineage is no longer there.
    ///
    /// # Arguments
    /// * `class` — `lineage_overview.class`.
    /// * `status` — `lineage_overview.status`.
    ///
    /// # Return
    /// [`LineageFate::Removed`] without a row, and for a class no fink-fat
    /// version writes (the lineage cannot be shown with a class).
    pub fn from_columns(class: Option<&str>, status: Option<&str>) -> Self {
        match class.and_then(LineageClass::from_column) {
            None => Self::Removed,
            Some(class) if status == Some("trashed") => Self::Trashed(class),
            Some(class) => Self::Active(class),
        }
    }
}

/// One lineage of a night's panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NightLineage {
    /// Engine id, the pagination key.
    pub lineage_id: i64,
    pub lineage_designation: String,
    /// Seeded by this night (rather than extended).
    pub is_new: bool,
    pub fate: LineageFate,
}

/// One page of a night's lineages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NightLineagePage {
    pub lineages: Vec<NightLineage>,
    /// The cursor of the next page (`after_lineage_id`), `None` on the
    /// last page.
    pub next_after: Option<i64>,
}

/// A row of [`fink_fat_sql::queries::nights::NIGHT_LINEAGES_QUERY`].
#[cfg(feature = "server")]
#[derive(sqlx::FromRow)]
struct NightLineageRow {
    lineage_id: i64,
    lineage_designation: String,
    is_new: bool,
    class: Option<String>,
    status: Option<String>,
}

#[cfg(feature = "server")]
impl From<NightLineageRow> for NightLineage {
    fn from(row: NightLineageRow) -> Self {
        Self {
            lineage_id: row.lineage_id,
            lineage_designation: row.lineage_designation,
            is_new: row.is_new,
            fate: LineageFate::from_columns(row.class.as_deref(), row.status.as_deref()),
        }
    }
}

/// Splits the `limit + 1` rows of a keyset query into a page and the
/// cursor of the next one.
///
/// # Arguments
/// * `rows` — up to `limit + 1` lineages, by increasing `lineage_id`.
/// * `limit` — the page size.
///
/// # Return
/// The first `limit` rows; the next cursor (the last kept id) only when
/// the extra row proves there is more.
#[cfg(any(feature = "server", test))]
fn into_page(mut rows: Vec<NightLineage>, limit: usize) -> NightLineagePage {
    let has_more = rows.len() > limit;
    rows.truncate(limit);
    let next_after = if has_more {
        rows.last().map(|row| row.lineage_id)
    } else {
        None
    };
    NightLineagePage {
        lineages: rows,
        next_after,
    }
}

/// The homepage's first read: data freshness, the top of the color scale
/// and the latest nights.
///
/// # Errors
/// Database errors.
#[server]
pub async fn get_nights_overview() -> Result<NightsOverview, ServerFnError> {
    use fink_fat_sql::queries::nights::{NIGHTS_OVERVIEW_QUERY, RECENT_NIGHTS_QUERY};

    let pool = crate::get_pool().await;
    let (last_synced_night, last_summary_night, max_received): (Option<i64>, Option<i64>, i64) =
        sqlx::query_as(NIGHTS_OVERVIEW_QUERY)
            .fetch_one(pool)
            .await
            .map_err(|e| ServerFnError::new(e.to_string()))?;
    let recent: Vec<NightCounts> = if last_summary_night.is_some() {
        sqlx::query_as(RECENT_NIGHTS_QUERY)
            .bind(RECENT_NIGHTS)
            .fetch_all(pool)
            .await
            .map_err(|e| ServerFnError::new(e.to_string()))?
    } else {
        Vec::new()
    };
    Ok(NightsOverview {
        last_synced_night,
        max_received,
        recent,
    })
}

/// The nights of an inclusive range (one calendar month).
///
/// # Arguments
/// * `from` — first `night_id`.
/// * `to` — last `night_id`.
///
/// # Return
/// The nights with a summary, oldest first.
///
/// # Errors
/// Database errors.
#[server]
pub async fn list_night_summaries(from: i64, to: i64) -> Result<Vec<NightCounts>, ServerFnError> {
    sqlx::query_as(fink_fat_sql::queries::nights::NIGHT_RANGE_QUERY)
        .bind(from)
        .bind(to)
        .fetch_all(crate::get_pool().await)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))
}

/// Every counter of one night.
///
/// # Return
/// `None` for a night without a summary.
///
/// # Errors
/// Database errors.
#[server]
pub async fn get_night_summary(night_id: i64) -> Result<Option<NightSummary>, ServerFnError> {
    sqlx::query_as(fink_fat_sql::queries::nights::NIGHT_SUMMARY_QUERY)
        .bind(night_id)
        .fetch_optional(crate::get_pool().await)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))
}

/// One page of the lineages a night extended or seeded.
///
/// # Arguments
/// * `night_id` — the night.
/// * `only_new` — keep only the lineages the night seeded.
/// * `after_lineage_id` — cursor: the `next_after` of the previous page,
///   `None` for the first page.
/// * `limit` — page size, clamped to `1..=200`.
///
/// # Errors
/// Database errors.
#[server]
pub async fn list_night_lineages(
    night_id: i64,
    only_new: bool,
    after_lineage_id: Option<i64>,
    limit: i64,
) -> Result<NightLineagePage, ServerFnError> {
    let limit = limit.clamp(1, MAX_NIGHT_LINEAGES_PAGE);
    let rows: Vec<NightLineageRow> =
        sqlx::query_as(fink_fat_sql::queries::nights::NIGHT_LINEAGES_QUERY)
            .bind(night_id)
            .bind(only_new)
            .bind(after_lineage_id.unwrap_or(-1))
            .bind(limit + 1)
            .fetch_all(crate::get_pool().await)
            .await
            .map_err(|e| ServerFnError::new(e.to_string()))?;
    let lineages = rows.into_iter().map(NightLineage::from).collect();
    Ok(into_page(lineages, limit as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lineage(lineage_id: i64) -> NightLineage {
        NightLineage {
            lineage_id,
            lineage_designation: format!("L{lineage_id}"),
            is_new: false,
            fate: LineageFate::Removed,
        }
    }

    #[test]
    fn fate_reads_class_and_status() {
        assert_eq!(
            LineageFate::from_columns(Some("protected"), Some("active")),
            LineageFate::Active(LineageClass::Protected)
        );
        assert_eq!(
            LineageFate::from_columns(Some("young"), Some("trashed")),
            LineageFate::Trashed(LineageClass::Young)
        );
        assert_eq!(LineageFate::from_columns(None, None), LineageFate::Removed);
        assert_eq!(
            LineageFate::from_columns(Some("unknown"), Some("active")),
            LineageFate::Removed
        );
    }

    #[test]
    fn a_full_page_plus_one_has_a_next_cursor() {
        let page = into_page((1..=4).map(lineage).collect(), 3);
        assert_eq!(page.lineages.len(), 3);
        assert_eq!(page.next_after, Some(3));
    }

    #[test]
    fn the_last_page_has_no_cursor() {
        let page = into_page((1..=3).map(lineage).collect(), 3);
        assert_eq!(page.lineages.len(), 3);
        assert_eq!(page.next_after, None);
        assert_eq!(into_page(Vec::new(), 3).next_after, None);
    }

    #[test]
    fn default_night_prefers_the_latest_summary() {
        let counts = |night_id| NightCounts {
            night_id,
            n_received: 1,
            n_accepted: 1,
            n_lineages_updated: 0,
            n_new_lineages: 0,
            n_trashed: 0,
        };
        let overview = NightsOverview {
            last_synced_night: Some(61_000),
            max_received: 1,
            recent: vec![counts(60_990), counts(60_989)],
        };
        assert_eq!(overview.default_night(), Some(60_990));
        assert_eq!(overview.data_as_of(), Some(61_000));

        let batch_only = NightsOverview {
            last_synced_night: Some(61_000),
            max_received: 0,
            recent: Vec::new(),
        };
        assert_eq!(batch_only.default_night(), Some(61_000));

        let empty = NightsOverview {
            last_synced_night: None,
            max_received: 0,
            recent: Vec::new(),
        };
        assert_eq!(empty.default_night(), None);
        assert_eq!(empty.data_as_of(), None);
    }
}
