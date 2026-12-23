//! Configuration of the initial orbit determination of the chains
//! ([`IodConfig`]).
//!
//! The defaults are the settings of the end-to-end validation of the
//! prototype (Rubin error model, RMS of normalized residuals at most 1):
//!
//! ```yaml
//! iod:
//!   error_model: LSST
//!   batch_gap: "8 h"
//!   max_normalized_rms: 1.0
//!   lineage_prior:
//!     position: "2 arcsec"
//!     rate_fraction: 0.1
//!     rate_floor: "60 arcsec/day"
//!     rho_fraction: 0.2
//!     rho_dot_fraction: 0.2
//!     rho_dot_floor: 0.001
//! ```

use fink_fat_orbit::{ErrorModel, OrbitError};
use photom::observer::error_model::ObsErrorModel;
use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::{FieldError, prefix_errors},
        units::de_time_days,
        validate_helpers::check_finite_positive,
    },
    topocentric_kf::lineage_filter::from_orbit::OrbitPrior,
};

/// Parameters of the initial orbit determination of the chains, and of the
/// lineages they start.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IodConfig {
    /// Astrometric error model of the fit: its floors replace smaller
    /// reported uncertainties.
    pub error_model: ObsErrorModel,
    /// Longest gap between two detections of one batch, in days: the
    /// uncertainties of a batch are inflated by the square root of its size
    /// (shared systematic errors).
    #[serde(deserialize_with = "de_time_days")]
    pub batch_gap: f64,
    /// Largest RMS of the normalized residuals of a Gauss orbit that starts
    /// a lineage.
    pub max_normalized_rms: f64,
    /// Prior of the lineage's filter around the Gauss state.
    pub lineage_prior: OrbitPrior,
}

impl IodConfig {
    /// The astrometric error model of the orbit determination: the table of
    /// [`Self::error_model`], with the batch correction over
    /// [`Self::batch_gap`].
    ///
    /// # Errors
    ///
    /// [`OrbitError`] when the error model's table does not load.
    pub fn build_error_model(&self) -> Result<ErrorModel, OrbitError> {
        ErrorModel::new(self.error_model, self.batch_gap)
    }
}

impl Default for IodConfig {
    fn default() -> Self {
        Self {
            error_model: ObsErrorModel::LSST,
            batch_gap: fink_fat_orbit::DEFAULT_GAP_MAX_DAYS,
            max_normalized_rms: 1.0,
            lineage_prior: OrbitPrior::default(),
        }
    }
}

impl Validate for IodConfig {
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        errors.extend(check_finite_positive(
            "batch_gap",
            self.batch_gap,
            "set a positive duration, e.g. \"8 h\"",
        ));
        errors.extend(check_finite_positive(
            "max_normalized_rms",
            self.max_normalized_rms,
            "set a positive RMS, e.g. 1.0",
        ));
        if let Err(e) = self.lineage_prior.validate() {
            errors.extend(prefix_errors(e, "lineage_prior"));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}
