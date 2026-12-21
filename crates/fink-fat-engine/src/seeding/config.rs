//! Configuration of the seeding ([`SeedingConfig`]): the `seeding` section
//! of the engine configuration, one sub-section per stage.
//!
//! ```yaml
//! seeding:
//!   intra_night:
//!     prior_file: /path/to/link_prior.ffllr
//!     # every other key has the validated default, see IntraNightConfig
//! ```

use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::{FieldError, prefix_errors},
    },
    seeding::intra_night::IntraNightConfig,
};

/// Parameters of the seeding, by stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SeedingConfig {
    /// The intra-night linking: detections of a night → tracklets.
    pub intra_night: IntraNightConfig,
}

impl Validate for SeedingConfig {
    /// Every stage's checks, under the stage's name.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        if let Err(e) = self.intra_night.validate() {
            errors.extend(prefix_errors(e, "intra_night"));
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
        };
        let errors = config.validate().unwrap_err();
        assert_eq!(errors[0].field, "intra_night.residual_sigma");
        assert!(SeedingConfig::default().validate().is_ok());
    }
}
