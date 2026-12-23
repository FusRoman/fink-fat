//! Configuration of the intra-night linking ([`IntraNightConfig`]).
//!
//! The defaults are the settings validated on the three-lunation simulation
//! of the seeding prototype (`floor=0.2, rank=dtsep, match=assign,
//! maxspeed2=300, cost2=llr, keep2=0`):
//!
//! ```yaml
//! intra_night:
//!   prior_file: /path/to/link_prior.ffllr   # required by `cost: llr` and `keep_min_llr`
//!   healpix_depth: 8
//!   max_mag_difference: 2.0
//!   residual_sigma: 5.0
//!   model_sigma: "0.2 arcsec"
//!   fallback_rank: dt_sep
//!   matcher: assign
//!   min_span: "10 min"
//!   field_of_view_deg2: 9.6
//!   first_pass:
//!     max_dt: "5 h"
//!     max_angular_speed: "40 arcmin/day"
//!     cost: gates
//!     min_llr: 0.0
//!   second_pass:
//!     max_dt: "5 h"
//!     max_angular_speed: "300 arcmin/day"
//!     cost: llr
//!     min_llr: 0.0
//!     keep_min_llr: 0.0
//! ```
//!
//! Durations, angles and rates accept a number in the canonical unit (days,
//! radians, radians per day) or a string with a unit, as everywhere in the
//! engine configuration ([`crate::engine_config::units`]). Unknown keys are
//! rejected.

use camino::Utf8PathBuf;
use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::FieldError,
        units::{de_ang_speed_rad_per_day, de_angle_rad, de_time_days},
        validate_helpers::{check_finite, check_finite_positive},
    },
    seeding::sky::ARCMIN,
};

/// How two tracks of one detection that both pass the speed gate are ranked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackRank {
    /// Smallest time gap; on a tie, the first found.
    Dt,
    /// Smallest time gap; on a tie, the smallest separation.
    DtSep,
    /// Smallest separation.
    Sep,
}

/// How the detections of one exposure are shared between the tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Matcher {
    /// One detection at a time, each taking its best free track.
    Greedy,
    /// All the detections together, by linear assignment: the set of links
    /// of best total score.
    Assign,
}

/// What ranks the links that pass the gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkCost {
    /// The gates' own measure: the normalized residual for a fitted track,
    /// the time gap then the separation for a track of one detection. A
    /// fitted link always beats a first link; every gated link is
    /// acceptable.
    Gates,
    /// The log-likelihood ratio of the link
    /// ([`crate::seeding::intra_night::prior`]); links at most `min_llr` are
    /// refused. Needs the link prior.
    Llr,
}

/// The gates and the cost of one pass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PassConfig {
    /// Longest gap between a track's last detection and the next one, in
    /// days.
    #[serde(deserialize_with = "de_time_days")]
    pub max_dt: f64,
    /// Largest apparent rate of a track of one detection, in rad/day.
    #[serde(deserialize_with = "de_ang_speed_rad_per_day")]
    pub max_angular_speed: f64,
    /// What ranks the links.
    pub cost: LinkCost,
    /// With [`LinkCost::Llr`], the smallest log-likelihood ratio of a link
    /// (exclusive). Ignored with [`LinkCost::Gates`].
    pub min_llr: f64,
}

impl PassConfig {
    /// Largest separation a track of one detection can reach, in radians.
    pub fn separation_cap(&self) -> f64 {
        (self.max_angular_speed * self.max_dt).max(0.0)
    }
}

impl Default for PassConfig {
    /// The first pass: 40′/day over at most 5 hours, ranked by the gates.
    fn default() -> Self {
        Self {
            max_dt: 5.0 / 24.0,
            max_angular_speed: 40.0 * ARCMIN,
            cost: LinkCost::Gates,
            min_llr: 0.0,
        }
    }
}

/// The second pass: the detections the first pass left alone, at a higher
/// speed (fast movers, mostly near-Earth objects).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SecondPassConfig {
    /// Longest gap between a track's last detection and the next one, in
    /// days.
    #[serde(deserialize_with = "de_time_days")]
    pub max_dt: f64,
    /// Largest apparent rate of a track of one detection, in rad/day.
    #[serde(deserialize_with = "de_ang_speed_rad_per_day")]
    pub max_angular_speed: f64,
    /// What ranks the links.
    pub cost: LinkCost,
    /// With [`LinkCost::Llr`], the smallest log-likelihood ratio of a link
    /// (exclusive).
    pub min_llr: f64,
    /// When set, the tracks of this pass whose first link has a
    /// log-likelihood ratio at most this value are undone after the pass:
    /// their detections stay alone. Guards the fast movers against chance
    /// pairs of false alerts. Needs the link prior.
    pub keep_min_llr: Option<f64>,
}

impl SecondPassConfig {
    /// The gates and cost of the pass.
    pub fn pass(&self) -> PassConfig {
        PassConfig {
            max_dt: self.max_dt,
            max_angular_speed: self.max_angular_speed,
            cost: self.cost,
            min_llr: self.min_llr,
        }
    }
}

impl Default for SecondPassConfig {
    /// 300′/day over at most 5 hours, links ranked and kept by their
    /// log-likelihood ratio.
    fn default() -> Self {
        Self {
            max_dt: 5.0 / 24.0,
            max_angular_speed: 300.0 * ARCMIN,
            cost: LinkCost::Llr,
            min_llr: 0.0,
            keep_min_llr: Some(0.0),
        }
    }
}

/// Parameters of the intra-night linking
/// ([`crate::seeding::intra_night::IntraNightLinker`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IntraNightConfig {
    /// The link-prior file ([`crate::seeding::intra_night::prior_file`]),
    /// made by `fink-fat-eval prior calibrate`. Required when
    /// [`IntraNightConfig::needs_prior`]: the linker refuses to start
    /// without it.
    pub prior_file: Option<Utf8PathBuf>,
    /// Depth of the HEALPix cells of the index of the active tracks
    /// (depth 8: cells of about 14′).
    pub healpix_depth: u8,
    /// Largest magnitude difference between a detection and the last one of
    /// the track it extends.
    pub max_mag_difference: f64,
    /// Gate of a fitted track: largest distance between the detection and
    /// the track's extrapolation, in standard deviations.
    pub residual_sigma: f64,
    /// Model error added in quadrature to the extrapolation of a fitted
    /// track, in radians: absorbs the curvature of the apparent motion and
    /// the detections' optimistic errors.
    #[serde(deserialize_with = "de_angle_rad")]
    pub model_sigma: f64,
    /// Ranking of the tracks of one detection, with [`LinkCost::Gates`].
    pub fallback_rank: FallbackRank,
    /// How the detections of an exposure share the tracks.
    pub matcher: Matcher,
    /// Shortest time between the first and last detections of a tracklet,
    /// in days; shorter tracks are dropped, since their rate is too poorly
    /// measured for the inter-night search.
    #[serde(deserialize_with = "de_time_days")]
    pub min_span: f64,
    /// Field of view of one exposure, in deg²: the density of an exposure's
    /// detections, in the link likelihood, is their number over this area
    /// (Rubin: 9.6 deg²).
    pub field_of_view_deg2: f64,
    /// The first pass, over every detection.
    pub first_pass: PassConfig,
    /// The second pass, over the detections the first one left alone;
    /// `None` for no second pass.
    pub second_pass: Option<SecondPassConfig>,
}

impl IntraNightConfig {
    /// Whether the configuration needs the link prior: a pass ranked by
    /// log-likelihood ratio, or the second-pass filter.
    pub fn needs_prior(&self) -> bool {
        self.first_pass.cost == LinkCost::Llr
            || self
                .second_pass
                .is_some_and(|p| p.cost == LinkCost::Llr || p.keep_min_llr.is_some())
    }
}

impl Default for IntraNightConfig {
    fn default() -> Self {
        Self {
            prior_file: None,
            healpix_depth: 8,
            max_mag_difference: 2.0,
            residual_sigma: 5.0,
            model_sigma: 0.2 * ARCMIN / 60.0,
            fallback_rank: FallbackRank::DtSep,
            matcher: Matcher::Assign,
            min_span: 10.0 / 1440.0,
            field_of_view_deg2: 9.6,
            first_pass: PassConfig::default(),
            second_pass: Some(SecondPassConfig::default()),
        }
    }
}

/// Checks of one pass, its fields named under `prefix`.
fn validate_pass(prefix: &str, pass: &PassConfig, errors: &mut Vec<FieldError>) {
    let field = |name: &str| format!("{prefix}.{name}");
    errors.extend(check_finite_positive(
        &field("max_dt"),
        pass.max_dt,
        "set a positive duration, e.g. \"5 h\"",
    ));
    errors.extend(check_finite_positive(
        &field("max_angular_speed"),
        pass.max_angular_speed,
        "set a positive rate, e.g. \"40 arcmin/day\"",
    ));
    errors.extend(check_finite(
        &field("min_llr"),
        pass.min_llr,
        "set a finite log-likelihood ratio, e.g. 0.0",
    ));
}

impl Validate for IntraNightConfig {
    /// Every value finite and in range, and the second pass faster than the
    /// first; every failure is reported.
    ///
    /// `prior_file` is not required here, so that the defaults validate
    /// without a file: the linker checks that the prior is present when
    /// [`IntraNightConfig::needs_prior`]
    /// ([`crate::seeding::intra_night::IntraNightLinker::new`]).
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        if !(1..=29).contains(&self.healpix_depth) {
            errors.push(
                FieldError::new(
                    "healpix_depth",
                    format!("must be in [1, 29], got {}", self.healpix_depth),
                )
                .with_hint("set a HEALPix depth such as 8"),
            );
        }
        errors.extend(check_finite_positive(
            "max_mag_difference",
            self.max_mag_difference,
            "set a positive magnitude difference, e.g. 2.0",
        ));
        errors.extend(check_finite_positive(
            "residual_sigma",
            self.residual_sigma,
            "set a positive number of standard deviations, e.g. 5.0",
        ));
        if !self.model_sigma.is_finite() || self.model_sigma < 0.0 {
            errors.push(
                FieldError::new(
                    "model_sigma",
                    format!("must be finite and non-negative, got {}", self.model_sigma),
                )
                .with_hint("set an angle, e.g. \"0.2 arcsec\""),
            );
        }
        if !self.min_span.is_finite() || self.min_span < 0.0 {
            errors.push(
                FieldError::new(
                    "min_span",
                    format!("must be finite and non-negative, got {}", self.min_span),
                )
                .with_hint("set a duration, e.g. \"10 min\""),
            );
        }
        errors.extend(check_finite_positive(
            "field_of_view_deg2",
            self.field_of_view_deg2,
            "set the field of view of one exposure in deg², e.g. 9.6 for Rubin",
        ));
        validate_pass("first_pass", &self.first_pass, &mut errors);
        if let Some(second) = &self.second_pass {
            validate_pass("second_pass", &second.pass(), &mut errors);
            if let Some(keep) = second.keep_min_llr {
                errors.extend(check_finite(
                    "second_pass.keep_min_llr",
                    keep,
                    "set a finite log-likelihood ratio, e.g. 0.0, or remove the key",
                ));
            }
            if second.max_angular_speed <= self.first_pass.max_angular_speed {
                errors.push(
                    FieldError::new(
                        "second_pass.max_angular_speed",
                        format!(
                            "must exceed the first pass's ({}), got {}",
                            self.first_pass.max_angular_speed, second.max_angular_speed
                        ),
                    )
                    .with_hint("the second pass is for the movers the first one is too slow for"),
                );
            }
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
    use crate::seeding::sky::ARCSEC;

    #[test]
    fn defaults_are_valid_and_need_the_prior() {
        let config = IntraNightConfig::default();
        assert!(config.validate().is_ok());
        assert!(config.needs_prior());
        assert!((config.model_sigma - 0.2 * ARCSEC).abs() < 1e-18);
    }

    #[test]
    fn yaml_with_units_is_parsed() {
        let yaml = r#"
            model_sigma: "0.3 arcsec"
            min_span: "15 min"
            matcher: greedy
            first_pass:
              max_angular_speed: "30 arcmin/day"
            second_pass: ~
        "#;
        let config: IntraNightConfig = serde_yaml::from_str(yaml).unwrap();
        assert!((config.model_sigma - 0.3 * ARCSEC).abs() < 1e-18);
        assert!((config.min_span - 15.0 / 1440.0).abs() < 1e-15);
        assert_eq!(config.matcher, Matcher::Greedy);
        assert!((config.first_pass.max_angular_speed - 30.0 * ARCMIN).abs() < 1e-15);
        assert!((config.first_pass.max_dt - 5.0 / 24.0).abs() < 1e-15);
        assert!(config.second_pass.is_none());
        assert!(!config.needs_prior());
    }

    #[test]
    fn unknown_keys_are_refused() {
        assert!(serde_yaml::from_str::<IntraNightConfig>("maxspeed2: 3").is_err());
    }

    #[test]
    fn every_failure_is_reported() {
        let config = IntraNightConfig {
            residual_sigma: -1.0,
            healpix_depth: 0,
            second_pass: Some(SecondPassConfig {
                max_angular_speed: 10.0 * ARCMIN,
                ..SecondPassConfig::default()
            }),
            ..IntraNightConfig::default()
        };
        let errors = config.validate().unwrap_err();
        let fields: Vec<&str> = errors.iter().map(|e| e.field.as_str()).collect();
        assert_eq!(
            fields,
            [
                "healpix_depth",
                "residual_sigma",
                "second_pass.max_angular_speed",
            ]
        );
    }
}
