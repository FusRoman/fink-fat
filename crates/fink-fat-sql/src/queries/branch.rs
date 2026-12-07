//! SQL text resolving a lineage to its best branch and reading that
//! branch's observations: the two reads behind an ADES export, shared by
//! `fink-fat submit` (synchronous `postgres`) and the explorer (async
//! `sqlx`), so both always export the same branch with the same
//! observations.

/// Resolves a lineage's best branch: the highest
/// `fink_fat_ranked_llr(cumulative_llr)` (non-finite values count as 0, see
/// that SQL function), the lowest `branch_id` on a tie — the rule of the
/// engine's `best_branch` module, also behind `lineage_overview`.
///
/// Bind `$1 = lineage_designation`.
///
/// Columns: `branch_id BIGINT`. At most one row; none for an unknown
/// lineage.
pub const RESOLVE_BEST_BRANCH_QUERY: &str = "
    SELECT branch_id
    FROM branches
    WHERE lineage_designation = $1
    ORDER BY fink_fat_ranked_llr(cumulative_llr) DESC, branch_id
    LIMIT 1
";

/// Fetches one branch's observations in track order, the exact column set
/// needed to build a [`fink_fat_ades::model::ObservationRow`].
///
/// Bind `$1 = branch_id`.
///
/// Columns: `id`, `object_id`, `position`, `mjd_tt`, `ra`, `ra_err`, `dec`,
/// `dec_err`, `magnitude`, `mag_err`, `filter`, `mpc_code_obs`, `survey`,
/// `night_id`, one row per observation.
pub const FETCH_BRANCH_OBSERVATIONS_QUERY: &str = "
    SELECT o.id, o.object_id, bo.position, o.mjd_tt, o.ra, o.ra_err, o.dec, o.dec_err,
           o.magnitude, o.mag_err, o.filter, o.mpc_code_obs, o.survey, o.night_id
    FROM branch_observations bo
    JOIN observations o ON o.id = bo.obs_id
    WHERE bo.branch_id = $1
    ORDER BY bo.position
";
