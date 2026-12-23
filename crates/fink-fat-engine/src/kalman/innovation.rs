//! The innovation of a measurement against a predicted filter: what the χ²
//! gate tests and what the measurement update consumes.
//!
//! It is computed once per (filter, measurement) pair by
//! [`KalmanFilter::innovation`](super::KalmanFilter::innovation), then read
//! by the gate ([`Innovation::d2`]) and handed as is to
//! [`KalmanFilter::update`](super::KalmanFilter::update): `S` is regularized
//! and inverted a single time.

use nalgebra::{Matrix2, Vector2};
use photom::coordinates::equatorial::EquCoord;

use super::sky::{regularize_covariance_2x2, try_invert_2x2, wrap_angle};

/// The innovation of one sky measurement `z = (α, δ)` against a filter
/// predicted to the measurement's epoch.
///
/// With the attributable observation model `h(x) = (α, δ)` and
/// `H = [I₂ | 0]`:
///
/// * `ν = z − h(x⁻)`, its right-ascension component wrapped into `(−π, π]`;
/// * `S = H P⁻ Hᵀ + R_eff`, `R_eff = diag(σ_α², σ_δ²) + σ_model²·I` the
///   measurement's own noise plus the model noise
///   ([`KalmanConfig::model_noise`](super::KalmanConfig::model_noise)),
///   regularized by [`regularize_covariance_2x2`] (a numerical safeguard
///   only);
/// * `d² = νᵀ S⁻¹ ν`, χ²(2)-distributed for a consistent filter (the NIS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Innovation {
    residual: Vector2<f64>,
    covariance: Matrix2<f64>,
    covariance_inv: Matrix2<f64>,
    noise: Matrix2<f64>,
    detection_noise: Matrix2<f64>,
    d2: f64,
}

impl Innovation {
    /// The innovation of `z` against the sky prediction `(ra, dec)` of
    /// covariance `sky_covariance` (`H P Hᵀ`, rad²), with the model noise
    /// `model_noise` (rad).
    ///
    /// `None` when `S` is not invertible (non-finite input).
    pub(crate) fn new(
        ra: f64,
        dec: f64,
        sky_covariance: Matrix2<f64>,
        z: &EquCoord,
        model_noise: f64,
    ) -> Option<Self> {
        let residual = Vector2::new(wrap_angle(z.ra - ra), z.dec - dec);
        // R_eff = R + σ_model²·I: the detection's own astrometric variance
        // plus the model noise (see `KalmanConfig::model_noise`).
        let detection_noise = measurement_noise(z);
        let noise = detection_noise + Matrix2::identity() * (model_noise * model_noise);
        let covariance = regularize_covariance_2x2(sky_covariance + noise);
        let covariance_inv = try_invert_2x2(&covariance)?;
        let d2 = (residual.transpose() * covariance_inv * residual)[(0, 0)];
        Some(Self {
            residual,
            covariance,
            covariance_inv,
            noise,
            detection_noise,
            d2,
        })
    }

    /// The residual `ν = z − h(x⁻)`, rad (RA component wrapped).
    pub fn residual(&self) -> Vector2<f64> {
        self.residual
    }

    /// The innovation covariance `S = H P⁻ Hᵀ + R`, regularized, rad².
    pub fn covariance(&self) -> Matrix2<f64> {
        self.covariance
    }

    /// `S⁻¹`, rad⁻².
    pub fn covariance_inv(&self) -> Matrix2<f64> {
        self.covariance_inv
    }

    /// The effective measurement noise `R_eff = diag(σ_α², σ_δ²) + σ_model²·I`,
    /// rad².
    pub fn noise(&self) -> Matrix2<f64> {
        self.noise
    }

    /// The detection's own astrometric noise `R = diag(σ_α², σ_δ²)`, rad²,
    /// without the model noise.
    pub fn detection_noise(&self) -> Matrix2<f64> {
        self.detection_noise
    }

    /// The normalized innovation squared `d² = νᵀ S⁻¹ ν`: the statistic of the
    /// χ² gate, χ²(2) for a consistent filter.
    pub fn d2(&self) -> f64 {
        self.d2
    }

    /// The predictive density `N(z; h(x⁻), S)`, rad⁻².
    pub fn density(&self) -> f64 {
        let det = self.covariance.determinant();
        (-0.5 * self.d2).exp() / (std::f64::consts::TAU * det.sqrt())
    }
}

/// The diagonal measurement noise `R = diag(σ_α², σ_δ²)` of `z`, rad².
#[inline]
pub(crate) fn measurement_noise(z: &EquCoord) -> Matrix2<f64> {
    Matrix2::from_diagonal(&Vector2::new(
        z.ra_error * z.ra_error,
        z.dec_error * z.dec_error,
    ))
}
