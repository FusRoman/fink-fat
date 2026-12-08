//! SQL text reading the inputs of the orbit-fit quality tier
//! (`fink_fat_types::quality_tier::assign_quality_tier`), shared by every
//! place that computes a tier: the explorer's homepage snapshot (async
//! `sqlx`, every branch at once), its lineage page (one branch) and
//! `fink-fat submit`'s eligibility gate (synchronous `postgres`, one branch
//! per lineage). One text per input, so the UI badge and the CLI gate can
//! never read them differently.
//!
//! Two shapes of each input:
//! - **every branch** ([`ELIGIBLE_BRANCH_QUERY`], [`LATEST_ORBIT_FIT_QUERY`],
//!   [`LATEST_ORBIT_FIT_FAILURE_QUERY`], [`CROSS_MATCH_LINEAGES_QUERY`]) for
//!   an index over the whole population;
//! - **one branch** ([`BRANCH_TIER_FACTS_QUERY`],
//!   [`BRANCH_LATEST_ORBIT_FIT_QUERY`], [`BRANCH_LATEST_FIT_FAILURE_QUERY`],
//!   [`LINEAGE_HAS_CROSS_MATCH_QUERY`]) for a single tier, without loading
//!   the whole population.
//!
//! The sampling inputs (observation count, arc, nights, well-sampled
//! nights) are the columns of `branches` the writers precompute from the
//! branch's matched observations, so no query aggregates over the two
//! largest observation tables.
//!
//! # Cross-match semantics
//!
//! A lineage "has a cross-match" if it has an active hit in either service,
//! each read the way its own status page reads it:
//! - **Skybot** (`skybot_obs_status`, one row per checked observation): hits
//!   accumulate across observations and checks and never clear, so a
//!   lineage counts as matched if *any* of its observations has a
//!   non-empty `hits` array;
//! - **CND** (`cnd_queries`, one row per check *attempt*): only the *most
//!   recent* attempt counts, so a lineage re-checked with no match today is
//!   not matched, even if an older attempt once found something.

/// SQL predicate "this row found at least one match": `hits` is a JSONB
/// array, and neither table has a dedicated count or boolean column.
macro_rules! has_hits {
    () => {
        "jsonb_array_length(hits) > 0"
    };
}

/// Every branch eligible for the bulk orbit fit
/// (`fink_fat_types::quality_tier::is_fit_eligible` in SQL), with its
/// lineage. Bind `$1 = MIN_OBSERVATIONS as i64`, `$2 = MIN_BASELINE_DAYS`
/// (from `fink_fat_types::quality_tier`).
///
/// Columns: `branch_id BIGINT`, `lineage_designation TEXT`.
pub const ELIGIBLE_BRANCH_QUERY: &str = "
    SELECT branch_id, lineage_designation
    FROM branches
    WHERE n_observations >= $1 AND arc_length_days >= $2
";

/// The sampling facts of one branch. Bind `$1 = branch_id`; feed
/// `n_observations` and `arc_length_days` to
/// `fink_fat_types::quality_tier::is_fit_eligible`.
///
/// Columns: `n_observations BIGINT`, `arc_length_days DOUBLE PRECISION`,
/// `n_nights BIGINT`, `well_sampled_nights BIGINT`. No row for an unknown
/// branch.
pub const BRANCH_TIER_FACTS_QUERY: &str = "
    SELECT n_observations, arc_length_days, n_nights, well_sampled_nights
    FROM branches
    WHERE branch_id = $1
";

/// Each branch's latest `orbit_fits` row, the fields of
/// `fink_fat_types::quality_tier::LatestFit`.
///
/// Columns: `branch_id BIGINT`, `fit_method TEXT`, `num_measurements INT`,
/// `fitted_at TIMESTAMPTZ`.
pub const LATEST_ORBIT_FIT_QUERY: &str = "
    SELECT DISTINCT ON (branch_id) branch_id, fit_method, num_measurements, fitted_at
    FROM orbit_fits
    WHERE branch_id IS NOT NULL
    ORDER BY branch_id, fitted_at DESC
";

/// [`LATEST_ORBIT_FIT_QUERY`] for one branch. Bind `$1 = branch_id`.
///
/// Columns: `fit_method TEXT`, `num_measurements INT`,
/// `fitted_at TIMESTAMPTZ`. No row for a branch never fitted.
pub const BRANCH_LATEST_ORBIT_FIT_QUERY: &str = "
    SELECT fit_method, num_measurements, fitted_at
    FROM orbit_fits
    WHERE branch_id = $1
    ORDER BY fitted_at DESC
    LIMIT 1
";

/// Each branch's latest failed bulk-fit attempt.
///
/// Columns: `branch_id BIGINT`, `attempted_at TIMESTAMPTZ`.
pub const LATEST_ORBIT_FIT_FAILURE_QUERY: &str = "
    SELECT DISTINCT ON (branch_id) branch_id, attempted_at
    FROM orbit_fit_failures
    ORDER BY branch_id, attempted_at DESC
";

/// [`LATEST_ORBIT_FIT_FAILURE_QUERY`] for one branch. Bind `$1 = branch_id`.
///
/// Columns: `attempted_at TIMESTAMPTZ`. No row for a branch that never
/// failed.
pub const BRANCH_LATEST_FIT_FAILURE_QUERY: &str = "
    SELECT attempted_at
    FROM orbit_fit_failures
    WHERE branch_id = $1
    ORDER BY attempted_at DESC
    LIMIT 1
";

/// Every lineage with an active cross-match hit (see the
/// [module doc](self#cross-match-semantics)).
///
/// Columns: `lineage_designation TEXT`, one row per lineage.
pub const CROSS_MATCH_LINEAGES_QUERY: &str = concat!(
    "
    SELECT lineage_designation FROM skybot_obs_status
    WHERE ",
    has_hits!(),
    "
    UNION
    SELECT lineage_designation FROM (
        SELECT DISTINCT ON (lineage_designation) lineage_designation, hits
        FROM cnd_queries
        ORDER BY lineage_designation, queried_at DESC
    ) latest_cnd
    WHERE ",
    has_hits!(),
    "
"
);

/// Whether one lineage has an active cross-match hit (see the
/// [module doc](self#cross-match-semantics)). Bind
/// `$1 = lineage_designation`.
///
/// Columns: one `BOOLEAN`.
pub const LINEAGE_HAS_CROSS_MATCH_QUERY: &str = concat!(
    "
    SELECT
        EXISTS (
            SELECT 1 FROM skybot_obs_status
            WHERE lineage_designation = $1 AND ",
    has_hits!(),
    "
        )
        OR COALESCE((
            SELECT ",
    has_hits!(),
    "
            FROM cnd_queries
            WHERE lineage_designation = $1
            ORDER BY queried_at DESC
            LIMIT 1
        ), false)
"
);
