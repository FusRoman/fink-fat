//! What the seeding reads and never changes ([`SeedingContext`]).

use fink_fat_orbit::ErrorModel;
use outfit::Gauss;

use crate::{
    engine_config::{Validate, error::ValidationErrors},
    seeding::{
        config::SeedingConfig,
        error::SeedingError,
        inter_night::InterNightSearch,
        intra_night::{IntraNightLinker, LinkPrior},
    },
};

/// The seeding's read-only context: the validated configuration of each
/// stage, the link prior and the astrometric error model.
///
/// Built once at start-up and shared by every night, from any thread. The
/// ephemerides are the Kalman context's, given to each
/// [`crate::seeding::SeedingState::close_night`].
#[derive(Clone, Debug)]
pub struct SeedingContext {
    config: SeedingConfig,
    intra_night: IntraNightLinker,
    inter_night: InterNightSearch,
    error_model: ErrorModel,
    gauss: Gauss,
}

impl SeedingContext {
    /// The context of `config`.
    ///
    /// # Arguments
    ///
    /// - `config` — the seeding configuration.
    /// - `prior` — the link prior of the intra-night linking, read from
    ///   `config.intra_night.prior_file` (`fink_fat_io::link_prior`);
    ///   required when the configuration ranks or filters links by
    ///   likelihood.
    ///
    /// # Errors
    ///
    /// - [`SeedingError::IntraNight`], [`SeedingError::InterNight`],
    ///   [`SeedingError::InvalidIodConfig`]: a stage's configuration is
    ///   invalid, or the link prior is missing;
    /// - [`SeedingError::ErrorModel`]: the error model's table does not
    ///   load.
    pub fn new(config: SeedingConfig, prior: Option<LinkPrior>) -> Result<Self, SeedingError> {
        let intra_night = IntraNightLinker::new(config.intra_night.clone(), prior)?;
        let inter_night =
            InterNightSearch::new(config.inter_night.clone(), config.intra_night.min_span)?;
        config
            .iod
            .validate()
            .map_err(|e| SeedingError::InvalidIodConfig(ValidationErrors(e)))?;
        let error_model = ErrorModel::new(config.iod.error_model, config.iod.batch_gap)
            .map_err(|e| SeedingError::ErrorModel(Box::new(e)))?;
        Ok(Self {
            config,
            intra_night,
            inter_night,
            error_model,
            gauss: Gauss::default(),
        })
    }

    /// The configuration.
    pub fn config(&self) -> &SeedingConfig {
        &self.config
    }

    /// The intra-night linker.
    pub fn intra_night(&self) -> &IntraNightLinker {
        &self.intra_night
    }

    /// The inter-night search.
    pub fn inter_night(&self) -> &InterNightSearch {
        &self.inter_night
    }

    /// The astrometric error model of the orbit determination.
    pub fn error_model(&self) -> &ErrorModel {
        &self.error_model
    }

    /// The Gauss method of the orbit determination.
    pub fn gauss(&self) -> &Gauss {
        &self.gauss
    }
}
