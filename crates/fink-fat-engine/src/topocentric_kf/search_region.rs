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
    engine_config::units::de_angle_arcsec, logging::LogTarget,
    topocentric_kf::single_kalman::update::wrap_angle,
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

/// A Gaussian on the sky: the predicted position of a detection,
/// `N(μ, S)` with `μ = (center_ra, center_dec)`.
///
/// `S⁻¹` and the normalization constant are computed once at construction,
/// since they are reused for every candidate tested against the Gaussian.
#[derive(Debug, Clone)]
pub struct SkyGaussian {
    /// Mean right ascension `μ_RA`, rad.
    pub center_ra: f64,
    /// Mean declination `μ_Dec`, rad.
    pub center_dec: f64,
    /// Covariance `S` of `(RA, Dec)`, rad².
    pub s: Matrix2<f64>,
    /// Cached `S⁻¹`.
    s_inv: Matrix2<f64>,
    /// Cached `1 / (2π √|S|)`.
    norm_const: f64,
}

impl SkyGaussian {
    /// The Gaussian of mean `(center_ra, center_dec)` (rad) and covariance
    /// `s` (rad²).
    ///
    /// `None` when `s` is not positive definite (determinant `≤ 0`, or not
    /// invertible).
    pub fn new(center_ra: f64, center_dec: f64, s: Matrix2<f64>) -> Option<Self> {
        let det = s.determinant();
        if det <= 0.0 {
            return None;
        }
        let s_inv = s.try_inverse()?;
        Some(Self {
            center_ra,
            center_dec,
            s,
            s_inv,
            norm_const: 1.0 / (std::f64::consts::TAU * det.sqrt()),
        })
    }

    /// Squared Mahalanobis distance `(z − μ)ᵀ S⁻¹ (z − μ)` of the sky
    /// position `z = (ra, dec)` (rad), RA difference wrapped into
    /// `(−π, π]`.
    pub fn mahalanobis2(&self, ra: f64, dec: f64) -> f64 {
        let nu = nalgebra::Vector2::new(wrap_angle(ra - self.center_ra), dec - self.center_dec);
        (nu.transpose() * self.s_inv * nu)[(0, 0)]
    }

    /// Whether `(ra, dec)` (rad) is inside the `chi2` ellipse
    /// (squared Mahalanobis distance `≤ chi2`).
    pub fn contains(&self, ra: f64, dec: f64, chi2: f64) -> bool {
        self.mahalanobis2(ra, dec) <= chi2
    }

    /// Density `N(z; μ, S)` at `z = (ra, dec)` (rad), in rad⁻².
    pub fn density(&self, ra: f64, dec: f64) -> f64 {
        self.norm_const * (-0.5 * self.mahalanobis2(ra, dec)).exp()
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

/// Largest eigenvalue of a symmetric 2 × 2 matrix, analytically: for
/// `S = [[a, b], [b, d]]`, `λ_max = (a + d)/2 + √(((a − d)/2)² + b²)`.
pub fn largest_eigenvalue_2x2(s: &Matrix2<f64>) -> f64 {
    let a = s[(0, 0)];
    let d = s[(1, 1)];
    let b = s[(0, 1)];
    let mid = (a + d) / 2.0;
    let half_diff = (a - d) / 2.0;
    mid + (half_diff * half_diff + b * b).sqrt()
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
