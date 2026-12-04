//! Error type of the SQL loaders.

use thiserror::Error;

/// Errors raised while writing fink-fat tables to Postgres.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SqlError {
    /// Connecting to Postgres, or any statement / `COPY` in the transaction,
    /// failed. The transaction is dropped without commit, so Postgres
    /// discards every change made so far.
    #[error("Postgres error: {0}")]
    Postgres(#[from] postgres::Error),

    /// A schema migration ([`crate::schema::migrate`]) failed — the batch is
    /// rolled back, the database stays at its previous version — or the
    /// migration history does not match this binary: an applied migration
    /// was edited since (divergent) or is unknown to this (older) binary
    /// (missing). See the crate README, "Schema migrations".
    #[error("schema migration error: {0}")]
    Migration(#[from] refinery::Error),

    /// A branch cannot get a [`hypothesis_id`](crate::build::hypothesis_id)
    /// per hypothesis: its bank holds
    /// [`HYPOTHESIS_ID_STRIDE`](crate::build::HYPOTHESIS_ID_STRIDE)
    /// hypotheses or more, or its `branch_id` is too large. Nothing is
    /// written.
    #[error(
        "branch {branch_id}: cannot number its {n_hypotheses} hypotheses \
         (at most {} per branch, branch_id at most 2^47)",
        crate::build::HYPOTHESIS_ID_STRIDE
    )]
    HypothesisIdOverflow {
        /// The branch.
        branch_id: i64,
        /// Its number of hypotheses.
        n_hypotheses: usize,
    },
}
