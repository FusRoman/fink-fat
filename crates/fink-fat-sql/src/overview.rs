//! `lineage_overview`: one row per lineage of the trajectory tables, its
//! best branch's figures and its lifecycle — what a lineage list sorts and
//! pages on, without scanning `branches`.
//!
//! # Derived, recomputed in SQL
//!
//! The table is a function of `branches` and `lineage_status`
//! ([`refresh_lineage_overview`]), run in the transaction of every write of
//! the trajectory tables, after `lineage_status`: the nightly delta, the
//! full rewrite, the reset and `convert`. It is recomputed for every
//! lineage, not only those the night touched: every live lineage gets new
//! branches each night (at least its null branch), so the only lineages a
//! restriction would skip are the trashed ones. Only the rows that change
//! are written (`IS DISTINCT FROM`), which keeps the table's churn — and its
//! indexes' — to the lineages that actually moved.
//!
//! Recomputing from the tables, rather than writing what the engine sent,
//! makes the table self-repairing like `lineage_status`: whatever path wrote
//! `branches`, the overview matches it at commit.
//!
//! # Best branch
//!
//! `DISTINCT ON (lineage_designation) … ORDER BY
//! fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC`: the rule of the
//! engine's [`best_branch`] module, applied by the SQL function the `V5`
//! migration creates.
//!
//! [`best_branch`]: fink_fat_engine::topocentric_kf::branching::best_branch

use postgres::GenericClient;

use crate::SqlError;

/// Delete the rows of lineages no longer in `branches`.
const DELETE_GONE: &str = "DELETE FROM lineage_overview AS o \
     WHERE NOT EXISTS (SELECT 1 FROM branches AS b \
     WHERE b.lineage_designation = o.lineage_designation)";

/// Insert or update the row of every lineage of `branches` from its best
/// branch and its `lineage_status` row, writing only rows that change.
const UPSERT_FROM_BRANCHES: &str = "INSERT INTO lineage_overview (lineage_designation, \
     lineage_id, best_branch_id, cumulative_llr, n_real_updates, arc_length_days, n_nights, \
     median_inter_night_dt_days, n_observations, well_sampled_nights, class, status) \
     SELECT best.lineage_designation, s.lineage_id, best.branch_id, best.ranked_llr, \
     best.n_real_updates, best.arc_length_days, best.n_nights, \
     best.median_inter_night_dt_days, best.n_observations, best.well_sampled_nights, \
     s.class, s.status \
     FROM (SELECT DISTINCT ON (lineage_designation) lineage_designation, branch_id, \
     fink_fat_ranked_llr(cumulative_llr) AS ranked_llr, n_real_updates, arc_length_days, \
     n_nights, median_inter_night_dt_days, n_observations, well_sampled_nights \
     FROM branches \
     ORDER BY lineage_designation, fink_fat_ranked_llr(cumulative_llr) DESC, branch_id) AS best \
     JOIN lineage_status AS s ON s.lineage_designation = best.lineage_designation \
     ON CONFLICT (lineage_designation) DO UPDATE SET lineage_id = EXCLUDED.lineage_id, \
     best_branch_id = EXCLUDED.best_branch_id, cumulative_llr = EXCLUDED.cumulative_llr, \
     n_real_updates = EXCLUDED.n_real_updates, arc_length_days = EXCLUDED.arc_length_days, \
     n_nights = EXCLUDED.n_nights, \
     median_inter_night_dt_days = EXCLUDED.median_inter_night_dt_days, \
     n_observations = EXCLUDED.n_observations, \
     well_sampled_nights = EXCLUDED.well_sampled_nights, class = EXCLUDED.class, \
     status = EXCLUDED.status \
     WHERE (lineage_overview.lineage_id, lineage_overview.best_branch_id, \
     lineage_overview.cumulative_llr, lineage_overview.n_real_updates, \
     lineage_overview.arc_length_days, lineage_overview.n_nights, \
     lineage_overview.median_inter_night_dt_days, lineage_overview.n_observations, \
     lineage_overview.well_sampled_nights, lineage_overview.class, lineage_overview.status) \
     IS DISTINCT FROM (EXCLUDED.lineage_id, EXCLUDED.best_branch_id, EXCLUDED.cumulative_llr, \
     EXCLUDED.n_real_updates, EXCLUDED.arc_length_days, EXCLUDED.n_nights, \
     EXCLUDED.median_inter_night_dt_days, EXCLUDED.n_observations, \
     EXCLUDED.well_sampled_nights, EXCLUDED.class, EXCLUDED.status)";

/// What [`refresh_lineage_overview`] changed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverviewCounts {
    /// Rows of lineages gone from `branches`, deleted.
    pub deleted: u64,
    /// Rows inserted or changed.
    pub upserted: u64,
}

/// Bring `lineage_overview` in line with `branches` and `lineage_status`
/// (see the [module doc](self)).
///
/// To run after `branches` and `lineage_status` are written, in the same
/// transaction. A lineage without a `lineage_status` row gets no overview
/// row; both are written from the same state, so this does not happen.
///
/// # Errors
/// [`SqlError::Postgres`] on statement failure: the caller's transaction is
/// then dropped with the rest of the write.
pub fn refresh_lineage_overview(
    client: &mut impl GenericClient,
) -> Result<OverviewCounts, SqlError> {
    let deleted = client.execute(DELETE_GONE, &[])?;
    let upserted = client.execute(UPSERT_FROM_BRANCHES, &[])?;
    Ok(OverviewCounts { deleted, upserted })
}
