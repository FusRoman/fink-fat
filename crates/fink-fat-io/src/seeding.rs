//! The seeding's read-only context, built from the configuration and the
//! link-prior file it names.
//!
//! [`SeedingContext::new`] takes the link prior already decoded; this module
//! reads it ([`crate::link_prior::load_for`]) and builds the context, once
//! at start-up, for every binary that advances nights.

use fink_fat_engine::seeding::{SeedingConfig, SeedingContext, SeedingError};
use thiserror::Error;

use crate::error::IoError;

/// Failure to build the seeding context.
#[derive(Debug, Error)]
pub enum SeedingContextError {
    /// The link-prior file named by `seeding.intra_night.prior_file` does
    /// not read.
    #[error("link prior: {0}")]
    LinkPrior(#[source] IoError),

    /// The seeding configuration is invalid, or needs a link prior it does
    /// not name.
    #[error("seeding: {0}")]
    Seeding(#[source] Box<SeedingError>),
}

/// The seeding context of `config`: reads the link prior it names, if any,
/// then builds the context.
///
/// # Errors
///
/// [`SeedingContextError::LinkPrior`] when the link-prior file does not
/// read, [`SeedingContextError::Seeding`] when the engine refuses the
/// configuration (see [`SeedingContext::new`]).
pub fn context(config: &SeedingConfig) -> Result<SeedingContext, SeedingContextError> {
    let prior = crate::link_prior::load_for(&config.intra_night)
        .map_err(SeedingContextError::LinkPrior)?
        .map(|file| file.prior);
    SeedingContext::new(config.clone(), prior)
        .map_err(|e| SeedingContextError::Seeding(Box::new(e)))
}

#[cfg(test)]
mod tests {
    use camino::Utf8PathBuf;

    use super::*;

    #[test]
    fn a_missing_prior_file_is_named() {
        let mut config = SeedingConfig::default();
        config.intra_night.prior_file = Some(Utf8PathBuf::from("/nonexistent/prior.ffllr"));
        match context(&config).unwrap_err() {
            SeedingContextError::LinkPrior(IoError::File { path, .. }) => {
                assert_eq!(path, "/nonexistent/prior.ffllr");
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
