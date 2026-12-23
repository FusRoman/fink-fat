//! Errors of the orbit-fitting crate.

use outfit::OutfitError;
use photom::observation_dataset::ObsId;
use photom::observer::error_model::ObsErrorModel;
use thiserror::Error;

/// Why a fit, a geometry update or an error-model load failed.
#[derive(Debug, Error)]
pub enum OrbitError {
    /// The observation's observer is a dataset-local custom observer
    /// (`ObserverId::IntId`) or unknown. The geometry of observations taken
    /// from datasets that no longer exist can only be computed for MPC
    /// observatories, whose definition does not depend on a dataset.
    #[error("observation {0} has no MPC observatory code")]
    ObserverWithoutMpcCode(ObsId),

    /// The bundled table of an astrometric error model could not be parsed.
    #[error("error model {model:?}: {message}")]
    ErrorModel {
        /// The model whose table failed to load.
        model: ObsErrorModel,
        /// The parser's message.
        message: String,
    },

    /// Outfit refused the computation: observer geometry (ephemeris or UT1
    /// lookup), Gauss IOD (no feasible triplet, no viable orbit), or
    /// differential correction (divergence, singular normal matrix, …).
    #[error(transparent)]
    Outfit(#[from] OutfitError),

    /// An orbit that converts to neither equinoctial nor Keplerian elements:
    /// a degenerate solution.
    #[error("orbit conversion failed: {0}")]
    Conversion(String),
}
