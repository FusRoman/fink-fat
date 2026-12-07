//! Whether a lineage has an active cross-match hit (CND or Skybot), used by
//! [`crate::homepage::quality_tier`] to split its top tiers into "genuinely
//! novel" versus "matches a known object" (see
//! [`crate::homepage::quality_tier::assign_quality_tier`]'s `has_cross_match`
//! parameter).
//!
//! Thin async wrappers around the query text shared with `fink-fat submit`
//! ([`fink_fat_sql::queries::quality_tier`], whose module doc explains how each
//! service's hits are read).

#[cfg(feature = "server")]
use sqlx::PgPool;

/// Whether `lineage_designation` has an active cross-match hit right now
/// ([`fink_fat_sql::queries::quality_tier::LINEAGE_HAS_CROSS_MATCH_QUERY`]).
///
/// # Arguments
///
/// * `pool` — the database connection pool.
/// * `lineage_designation` — the lineage to check.
///
/// # Return
///
/// `true` if either service currently reports a match for this lineage.
///
/// # Errors
///
/// The query failing.
#[cfg(feature = "server")]
pub async fn lineage_has_cross_match(
    pool: &PgPool,
    lineage_designation: &str,
) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar(fink_fat_sql::queries::quality_tier::LINEAGE_HAS_CROSS_MATCH_QUERY)
        .bind(lineage_designation)
        .fetch_one(pool)
        .await
}

/// Every lineage that currently has an active cross-match hit
/// ([`fink_fat_sql::queries::quality_tier::CROSS_MATCH_LINEAGES_QUERY`]), for the
/// homepage snapshot's batch quality-tier computation.
///
/// # Arguments
///
/// * `pool` — the database connection pool.
///
/// # Return
///
/// The set of matched lineages' designations.
///
/// # Errors
///
/// The query failing.
#[cfg(feature = "server")]
pub async fn build_cross_match_index(
    pool: &PgPool,
) -> Result<std::collections::HashSet<Box<str>>, sqlx::Error> {
    let rows: Vec<String> =
        sqlx::query_scalar(fink_fat_sql::queries::quality_tier::CROSS_MATCH_LINEAGES_QUERY)
            .fetch_all(pool)
            .await?;

    Ok(rows.into_iter().map(String::into_boxed_str).collect())
}
