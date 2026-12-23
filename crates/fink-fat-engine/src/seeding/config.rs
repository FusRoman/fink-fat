//! Configuration of the seeding ([`SeedingConfig`]): the `seeding` section
//! of the engine configuration, one sub-section per stage.
//!
//! ```yaml
//! seeding:
//!   intra_night:
//!     prior_file: /path/to/link_prior.ffllr
//!     # every other key has the validated default, see IntraNightConfig
//!   inter_night:
//!     # see InterNightConfig
//!   iod:
//!     # see IodConfig
//! ```

use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::{FieldError, prefix_errors},
    },
    seeding::{inter_night::InterNightConfig, intra_night::IntraNightConfig, iod::IodConfig},
};

/// Parameters of the seeding, by stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SeedingConfig {
    /// The intra-night linking: detections of a night → tracklets.
    pub intra_night: IntraNightConfig,
    /// The inter-night search: tracklets of the window → links.
    pub inter_night: InterNightConfig,
    /// The orbit determination of the chains, and the lineages they start.
    pub iod: IodConfig,
}

impl Validate for SeedingConfig {
    /// Every stage's checks, under the stage's name.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        if let Err(e) = self.intra_night.validate() {
            errors.extend(prefix_errors(e, "intra_night"));
        }
        if let Err(e) = self.inter_night.validate() {
            errors.extend(prefix_errors(e, "inter_night"));
        }
        if let Err(e) = self.iod.validate() {
            errors.extend(prefix_errors(e, "iod"));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_are_prefixed_by_the_stage() {
        let config = SeedingConfig {
            intra_night: IntraNightConfig {
                residual_sigma: 0.0,
                ..IntraNightConfig::default()
            },
            inter_night: InterNightConfig {
                chi_max: -1.0,
                ..InterNightConfig::default()
            },
            iod: IodConfig {
                max_normalized_rms: 0.0,
                ..IodConfig::default()
            },
        };
        let errors = config.validate().unwrap_err();
        assert_eq!(errors[0].field, "intra_night.residual_sigma");
        assert_eq!(errors[1].field, "inter_night.chi_max");
        assert_eq!(errors[2].field, "iod.max_normalized_rms");
        assert!(SeedingConfig::default().validate().is_ok());
    }
}
