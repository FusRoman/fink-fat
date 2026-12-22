//! # Lineage-filter settings (`LineageFilterConfig`)
//!
//! The settings of the Kalman filter each lineage carries
//! ([`LineageFilter`](crate::topocentric_kf::lineage_filter::LineageFilter)),
//! in the order they act at a visit:
//!
//! 1. `search_region_chi2` sizes the cone in which the visit's candidates
//!    are looked for ([`SearchRegion`](crate::topocentric_kf::search_region::SearchRegion));
//! 2. `gate_chi2` is the χ² gate a candidate's innovation must pass before
//!    it updates the filter;
//! 3. `slope_parameter_g` removes the phase term from the absolute
//!    magnitude each associated detection implies.

use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::FieldError,
        validate_helpers::{check_finite_in_range, check_finite_positive},
    },
    topocentric_kf::branching::detection_probability,
};

/// Gate, search-region and photometric settings of the lineage filters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LineageFilterConfig {
    /// χ² gate on the innovation (2 degrees of freedom): a candidate whose
    /// squared Mahalanobis distance exceeds it does not update the filter.
    ///
    /// Dimensionless, strictly positive. Typical values: `13.8 ≈ 99.9 %`,
    /// `23.0 ≈ 99.999 %`. Too tight a gate cuts a lineage whose covariance
    /// is slightly overconfident: inconsistency is handled by the covariance
    /// inflation of the propagation (driven by the NIS) instead.
    pub gate_chi2: f64,

    /// IAU slope parameter `G` used to correct absolute magnitudes for solar
    /// phase angle. `None` disables the correction entirely.
    ///
    /// Dimensionless, expected in `[0, 1]`.
    ///
    /// The apparent magnitude of an asteroid depends on the Sun–object–observer
    /// angle: an object fades as it moves away from opposition, by up to ~0.8
    /// mag over the 0–25° range typical of main-belt observations. Without this
    /// term the absolute magnitude inferred from a detection is not a property
    /// of the object but of the geometry it happened to be seen at.
    ///
    /// `0.15` is the standard assumption for an asteroid whose slope has not
    /// been measured (fitting `G` needs a densely sampled phase curve, which no
    /// object here has). `None` exists to isolate this term's effect when
    /// reading a run, not as a normal operating mode.
    ///
    /// See [`DEFAULT_SLOPE_PARAMETER_G`](crate::topocentric_kf::branching::detection_probability::DEFAULT_SLOPE_PARAMETER_G).
    pub slope_parameter_g: Option<f64>,

    /// χ² size of the search region only, decoupled from `gate_chi2`.
    ///
    /// Dimensionless, strictly positive. The cone radius of the
    /// [`SearchRegion`](crate::topocentric_kf::search_region::SearchRegion)
    /// is `√(search_region_chi2 · λ_max(S))`, bounded by the radius strategy
    /// of the advance parameters.
    ///
    /// Setting it independently of `gate_chi2` lets the gate stay tight
    /// while the search region remains generous enough to contain the next
    /// detection even when the filter is slightly overconfident. `400.0`
    /// (20σ) is a reasonable default: large enough to tolerate mild filter
    /// inconsistency without saturating the radius clamp for a converged
    /// filter.
    pub search_region_chi2: f64,
}

impl Default for LineageFilterConfig {
    fn default() -> Self {
        Self {
            gate_chi2: 23.0,
            slope_parameter_g: Some(detection_probability::DEFAULT_SLOPE_PARAMETER_G),
            search_region_chi2: 400.0,
        }
    }
}

impl Validate for LineageFilterConfig {
    /// Validate numeric ranges, accumulating every failure found instead of
    /// stopping at the first one.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();

        if let Some(e) = check_finite_positive(
            "gate_chi2",
            self.gate_chi2,
            "set gate_chi2 to a strictly positive chi-square threshold, e.g. 23.0 (~99.999%)",
        ) {
            errors.push(e);
        }
        // `None` is a valid setting (correction disabled), so only a supplied
        // value is range-checked.
        if let Some(g) = self.slope_parameter_g
            && let Some(e) = check_finite_in_range(
                "slope_parameter_g",
                g,
                0.0,
                1.0,
                "set slope_parameter_g to a value in [0, 1] (0.15 is the IAU default), or null to disable the phase correction",
            )
        {
            errors.push(e);
        }
        if let Some(e) = check_finite_positive(
            "search_region_chi2",
            self.search_region_chi2,
            "set search_region_chi2 to a strictly positive chi-square threshold, e.g. 400.0 (20 sigma)",
        ) {
            errors.push(e);
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}
