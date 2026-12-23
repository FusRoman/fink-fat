//! The sky region where a lineage's next detection is looked for.
//!
//! At each visit, a lineage's filter predicts the detection's sky position
//! as one Gaussian, [`SkyGaussian`]: mean `μ` the predicted `(RA, Dec)`,
//! covariance the innovation covariance `S = H P Hᵀ + R`. The candidate
//! search then works in two stages:
//!
//! 1. a cone query of the visit's spatial index around `μ`, of radius
//!    [`SearchRegion::radius_rad`] — a coarse but cheap pre-selection;
//! 2. on the observations returned, the Mahalanobis gate
//!    ([`SkyGaussian::contains`]) and the predictive likelihood
//!    ([`SkyGaussian::density`]).
//!
//! The cone radius is `√(χ²_region · λ_max(S))`, the semi-major axis of the
//! `χ²_region` ellipse, optionally bounded by a hard clamp
//! ([`RadiusStrategy`]).

use nalgebra::Matrix2;
use serde::{Deserialize, Serialize};

use crate::{
    engine_config::units::de_angle_arcsec,
    kalman::{SkyGaussian, sky::largest_eigenvalue_2x2},
    logging::LogTarget,
};

/// Structured log events of the search-region construction. See
/// [`crate::logging`] for the `.emit()` pattern. `trace` only: emitted once
/// per lineage per visit.
pub enum SearchRegionEvent {
    /// A search region was built.
    SearchRegionComputed {
        center_ra_deg: f64,
        center_dec_deg: f64,
        radius_arcsec: f64,
    },
}

crate::impl_log_target!(
    SearchRegionEvent,
    "search_region",
    "Search-region construction from a lineage's predicted sky position",
    [tracing::Level::TRACE]
);

impl SearchRegionEvent {
    pub fn emit(&self) {
        match self {
            SearchRegionEvent::SearchRegionComputed {
                center_ra_deg,
                center_dec_deg,
                radius_arcsec,
            } => tracing::trace!(
                target: SearchRegionEvent::TARGET, center_ra_deg, center_dec_deg, radius_arcsec,
                "Search region computed"
            ),
        }
    }
}

/// How the cone radius of a [`SearchRegion`] is bounded.
///
/// The unbounded radius is `√(χ²_region · λ_max(S))`, the semi-major axis of
/// the `χ²_region` ellipse of the predicted Gaussian.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum RadiusStrategy {
    /// The semi-major axis of the ellipse, unbounded.
    #[default]
    Covariance,
    /// The semi-major axis of the ellipse, capped at `max_arcsec`. A safety
    /// net for young or long-coasting lineages, whose predicted covariance
    /// can span degrees and would make the cone query return most of the
    /// visit.
    Clamped {
        /// Maximum radius, arcsec. Parsed with [`de_angle_arcsec`], so
        /// `"30 arcmin"` and `"0.5 deg"` are accepted.
        #[serde(deserialize_with = "de_angle_arcsec")]
        max_arcsec: f64,
    },
}

impl RadiusStrategy {
    /// Cone radius (rad) for the covariance `s` (rad²) at the χ² size
    /// `region_chi2`.
    pub fn radius(self, s: &Matrix2<f64>, region_chi2: f64) -> f64 {
        let radius = (region_chi2 * largest_eigenvalue_2x2(s)).sqrt();
        match self.clamp_rad() {
            Some(clamp) => radius.min(clamp),
            None => radius,
        }
    }

    /// The hard cap on the radius, rad; `None` for
    /// [`RadiusStrategy::Covariance`].
    pub fn clamp_rad(self) -> Option<f64> {
        match self {
            RadiusStrategy::Covariance => None,
            RadiusStrategy::Clamped { max_arcsec } => Some((max_arcsec / 3600.0_f64).to_radians()),
        }
    }
}

/// The region where a lineage's next detection is looked for: the
/// predicted Gaussian and the radius of the cone that pre-selects the
/// candidates (see the [module docs](self)).
#[derive(Debug, Clone)]
pub struct SearchRegion {
    /// Predicted sky position of the detection.
    pub prediction: SkyGaussian,
    /// Radius of the cone query around the predicted position, rad.
    pub radius_rad: f64,
}

impl SearchRegion {
    /// The region around `prediction`: cone of radius
    /// [`RadiusStrategy::radius`] at the χ² size `region_chi2`.
    ///
    /// `region_chi2` sizes the cone only, and is deliberately looser than
    /// the gate the candidates must then pass (`gate_chi2`): a cone sized on
    /// the gate shrinks with it and loses detections an overconfident filter
    /// would still accept after its update.
    pub fn new(prediction: SkyGaussian, region_chi2: f64, radius_strategy: RadiusStrategy) -> Self {
        let radius_rad = radius_strategy.radius(&prediction.s, region_chi2);
        SearchRegionEvent::SearchRegionComputed {
            center_ra_deg: prediction.center_ra.to_degrees(),
            center_dec_deg: prediction.center_dec.to_degrees(),
            radius_arcsec: radius_rad.to_degrees() * 3600.0,
        }
        .emit();
        Self {
            prediction,
            radius_rad,
        }
    }

    /// Predicted right ascension, rad.
    pub fn center_ra(&self) -> f64 {
        self.prediction.center_ra
    }

    /// Predicted declination, rad.
    pub fn center_dec(&self) -> f64 {
        self.prediction.center_dec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);

    fn isotropic(sigma: f64) -> SkyGaussian {
        SkyGaussian::new(1.0, 0.2, Matrix2::identity() * sigma * sigma).unwrap()
    }

    #[test]
    fn singular_covariance_has_no_gaussian() {
        assert!(SkyGaussian::new(0.0, 0.0, Matrix2::zeros()).is_none());
    }

    #[test]
    fn mahalanobis_distance_is_in_sigma_units() {
        let g = isotropic(5.0 * ARCSEC);
        let d2 = g.mahalanobis2(1.0 + 3.0 * 5.0 * ARCSEC, 0.2);
        assert!((d2 - 9.0).abs() < 1e-9);
        assert!(g.contains(1.0 + 3.0 * 5.0 * ARCSEC, 0.2, 9.0 + 1e-9));
        assert!(!g.contains(1.0 + 3.0 * 5.0 * ARCSEC, 0.2, 8.9));
    }

    #[test]
    fn density_peaks_at_the_mean() {
        let g = isotropic(5.0 * ARCSEC);
        assert!(g.density(1.0, 0.2) > g.density(1.0 + 5.0 * ARCSEC, 0.2));
    }

    #[test]
    fn radius_is_the_semi_major_axis_capped_by_the_clamp() {
        let s = Matrix2::new(4.0, 0.0, 0.0, 1.0) * ARCSEC * ARCSEC;
        let free = RadiusStrategy::Covariance.radius(&s, 25.0);
        assert!((free - 10.0 * ARCSEC).abs() < 1e-15);

        let clamped = RadiusStrategy::Clamped { max_arcsec: 3.0 }.radius(&s, 25.0);
        assert!((clamped - 3.0 * ARCSEC).abs() < 1e-15);
    }

    #[test]
    fn largest_eigenvalue_of_a_rotated_matrix() {
        // Eigenvalues 3 and 1, rotated by 45°.
        let s = Matrix2::new(2.0, 1.0, 1.0, 2.0);
        assert!((largest_eigenvalue_2x2(&s) - 3.0).abs() < 1e-12);
    }
}
