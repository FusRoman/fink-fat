//! Configuration of the inter-night search ([`InterNightConfig`]).
//!
//! The defaults are the settings validated on the three-lunation simulation
//! of the seeding prototype (`analytic, disknoise=0.3`, bands `1-5, 5-100`,
//! then a causal second pass `0.05-1:15` with the tube and
//! `--rho-max-below 2`):
//!
//! ```yaml
//! inter_night:
//!   first_pass:
//!     bands:
//!       - { rho_min: 1.0, rho_max: 5.0, max_delay: 15 }
//!       - { rho_min: 5.0, rho_max: 100.0, max_delay: 15 }
//!     tube: false
//!   second_pass:
//!     bands:
//!       - { rho_min: 0.05, rho_max: 1.0, max_delay: 15 }
//!     tube: true
//!     short_delay: 3
//!     rho_max_below: 2.0
//!   disk_margin: "0.5 arcmin"
//!   disk_noise: "0.3 arcsec"
//!   miss_max: "300 arcsec"
//!   bound_sigma: 3.0
//!   chi_max: 2.0
//!   model_sigma: 0.0
//! ```
//!
//! Distances are in au; angles accept a number in radians or a string with
//! a unit ([`crate::engine_config::units`]). Unknown keys are rejected.

use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::FieldError,
        units::de_angle_rad,
        validate_helpers::{check_finite_nonneg, check_finite_positive},
    },
    seeding::sky::{ARCMIN, ARCSEC},
};

/// A range of topocentric distances searched for a seed, and the longest
/// delay it is searched at.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistanceBand {
    /// Lower end, in au (included).
    pub rho_min: f64,
    /// Upper end, in au (excluded).
    pub rho_max: f64,
    /// Longest delay, in nights, between a seed's night and the night
    /// searched.
    pub max_delay: u32,
}

impl DistanceBand {
    /// `(rho_min, rho_max)`, in au.
    pub fn range(&self) -> (f64, f64) {
        (self.rho_min, self.rho_max)
    }
}

/// The bands of one pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PassConfig {
    /// The distance bands, searched one after the other: each candidate
    /// keeps the band where it fits best.
    pub bands: Vec<DistanceBand>,
    /// Select the candidates by the tube around the band's image instead of
    /// the disk that contains it ([`crate::seeding::inter_night::tube`]):
    /// far fewer candidates for the near bands, whose image is a thin
    /// surface spread over a wide disk. The disk is kept when the image
    /// covers too much sky.
    pub tube: bool,
}

impl Default for PassConfig {
    /// The first pass: the main belt and beyond, 1–5 and 5–100 au, over 15
    /// nights, by the disk.
    fn default() -> Self {
        Self {
            bands: vec![
                DistanceBand {
                    rho_min: 1.0,
                    rho_max: 5.0,
                    max_delay: 15,
                },
                DistanceBand {
                    rho_min: 5.0,
                    rho_max: 100.0,
                    max_delay: 15,
                },
            ],
            tube: false,
        }
    }
}

/// The second pass: the near distances, for the seeds the first pass has
/// not linked.
///
/// It is causal: at the night being closed, a seed takes part if no
/// first-pass link has been found for it, on an earlier night or on this
/// one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SecondPassConfig {
    /// The distance bands, as in [`PassConfig::bands`].
    pub bands: Vec<DistanceBand>,
    /// Select the candidates by the tube, as in [`PassConfig::tube`].
    pub tube: bool,
    /// Delay, in nights, up to which every seed is searched.
    pub short_delay: u32,
    /// Past `short_delay`, only the seeds whose admissible region ends
    /// below this distance (au) are searched: the near ones, whose fast and
    /// curved motion the first pass misses. `None` searches every seed up
    /// to each band's delay.
    pub rho_max_below: Option<f64>,
}

impl Default for SecondPassConfig {
    /// 0.05–1 au over 15 nights, by the tube; past 3 nights, only the seeds
    /// bound nowhere beyond 2 au.
    fn default() -> Self {
        Self {
            bands: vec![DistanceBand {
                rho_min: 0.05,
                rho_max: 1.0,
                max_delay: 15,
            }],
            tube: true,
            short_delay: 3,
            rho_max_below: Some(2.0),
        }
    }
}

/// Parameters of the inter-night search
/// ([`crate::seeding::inter_night::InterNightSearch`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InterNightConfig {
    /// The first pass, over every seed.
    pub first_pass: PassConfig,
    /// The second pass; `None` for none.
    pub second_pass: Option<SecondPassConfig>,
    /// Margin of the disk around the band's image, in radians.
    #[serde(deserialize_with = "de_angle_rad")]
    pub disk_margin: f64,
    /// Position noise of the seed's ends, in radians: the disk grows by
    /// this over the seed's span, times the delay, since the band's image
    /// is drawn with the seed's measured rate. The tube uses at least
    /// 0.3″ for the candidates' own rates.
    #[serde(deserialize_with = "de_angle_rad")]
    pub disk_noise: f64,
    /// Largest distance between the candidate's first detection and the
    /// nearest orbit of the band, in radians: the corridor's gate.
    #[serde(deserialize_with = "de_angle_rad")]
    pub miss_max: f64,
    /// Tolerance on the seed's rate, in standard deviations, when deciding
    /// at which distances a bound orbit exists: a noisy rate must not hide
    /// the near distances. The fit stays strictly bound.
    pub bound_sigma: f64,
    /// Largest normalized χ of the fit through the four detections (the
    /// seed's two ends, the candidate's two ends): `√(χ²/6)` of the six
    /// residuals over their errors.
    pub chi_max: f64,
    /// Model error added in quadrature to every astrometric error of the
    /// fit, in radians.
    #[serde(deserialize_with = "de_angle_rad")]
    pub model_sigma: f64,
}

impl InterNightConfig {
    /// Longest delay searched, in nights: the seeding window.
    pub fn window(&self) -> u32 {
        let second = self.second_pass.iter().flat_map(|p| &p.bands);
        self.first_pass
            .bands
            .iter()
            .chain(second)
            .map(|b| b.max_delay)
            .max()
            .unwrap_or(0)
    }
}

impl Default for InterNightConfig {
    fn default() -> Self {
        Self {
            first_pass: PassConfig::default(),
            second_pass: Some(SecondPassConfig::default()),
            disk_margin: 0.5 * ARCMIN,
            disk_noise: 0.3 * ARCSEC,
            miss_max: 300.0 * ARCSEC,
            bound_sigma: 3.0,
            chi_max: 2.0,
            model_sigma: 0.0,
        }
    }
}

/// Checks of the bands of one pass, named under `prefix`.
fn validate_bands(prefix: &str, bands: &[DistanceBand], errors: &mut Vec<FieldError>) {
    if bands.is_empty() {
        errors.push(
            FieldError::new(format!("{prefix}.bands"), "must not be empty").with_hint(
                "set at least one band, e.g. { rho_min: 1.0, rho_max: 5.0, max_delay: 15 }",
            ),
        );
    }
    for (k, band) in bands.iter().enumerate() {
        let field = |name: &str| format!("{prefix}.bands[{k}].{name}");
        errors.extend(check_finite_positive(
            &field("rho_min"),
            band.rho_min,
            "set a positive distance in au, e.g. 1.0",
        ));
        if !(band.rho_max.is_finite() && band.rho_max > band.rho_min) {
            errors.push(
                FieldError::new(
                    field("rho_max"),
                    format!(
                        "must be finite and above rho_min ({}), got {}",
                        band.rho_min, band.rho_max
                    ),
                )
                .with_hint("set a distance in au above rho_min, e.g. 5.0"),
            );
        }
        if band.max_delay == 0 {
            errors.push(
                FieldError::new(field("max_delay"), "must be at least 1 night, got 0")
                    .with_hint("set a number of nights, e.g. 15"),
            );
        }
    }
}

impl Validate for InterNightConfig {
    /// Every value finite and in range; every failure is reported.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        validate_bands("first_pass", &self.first_pass.bands, &mut errors);
        if let Some(second) = &self.second_pass {
            validate_bands("second_pass", &second.bands, &mut errors);
            if let Some(rho) = second.rho_max_below {
                errors.extend(check_finite_positive(
                    "second_pass.rho_max_below",
                    rho,
                    "set a positive distance in au, e.g. 2.0, or remove the key",
                ));
            }
        }
        for (name, value, hint) in [
            (
                "disk_margin",
                self.disk_margin,
                "set an angle, e.g. \"0.5 arcmin\"",
            ),
            (
                "disk_noise",
                self.disk_noise,
                "set an angle, e.g. \"0.3 arcsec\"",
            ),
            (
                "bound_sigma",
                self.bound_sigma,
                "set a number of standard deviations, e.g. 3.0",
            ),
            ("model_sigma", self.model_sigma, "set an angle, e.g. 0.0"),
        ] {
            errors.extend(check_finite_nonneg(name, value, hint));
        }
        errors.extend(check_finite_positive(
            "miss_max",
            self.miss_max,
            "set a positive angle, e.g. \"300 arcsec\"",
        ));
        errors.extend(check_finite_positive(
            "chi_max",
            self.chi_max,
            "set a positive normalized chi, e.g. 2.0",
        ));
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
    fn defaults_validate_and_window_is_fifteen_nights() {
        let config = InterNightConfig::default();
        assert!(config.validate().is_ok());
        assert_eq!(config.window(), 15);
    }

    #[test]
    fn yaml_with_units() {
        let config: InterNightConfig = serde_yaml::from_str(
            "first_pass:\n  bands:\n    - { rho_min: 2.0, rho_max: 4.0, max_delay: 7 }\n\
             second_pass: null\nmiss_max: \"5 arcmin\"\n",
        )
        .unwrap();
        assert_eq!(config.window(), 7);
        assert!(config.second_pass.is_none());
        assert!((config.miss_max - 300.0 * ARCSEC).abs() < 1e-15);
        assert!(serde_yaml::from_str::<InterNightConfig>("unknown: 1").is_err());
    }

    #[test]
    fn invalid_bands_are_reported_with_their_path() {
        let mut config = InterNightConfig::default();
        config.first_pass.bands[1].rho_max = 1.0;
        config.second_pass.as_mut().unwrap().bands.clear();
        let errors = config.validate().unwrap_err();
        let fields: Vec<&str> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(fields, ["first_pass.bands[1].rho_max", "second_pass.bands"]);
    }
}
