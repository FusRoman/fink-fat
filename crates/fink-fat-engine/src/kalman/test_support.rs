//! Synthetic truth for the tests: an Earth-like observer, a main-belt
//! object, filters built on them and noisy measurements.
//!
//! Everything here is deterministic: the noise comes from a seeded
//! generator ([`Gaussian`]), so a failing test fails the same way every run.

use nalgebra::{Matrix6, Vector3, Vector6};
use photom::coordinates::equatorial::EquCoord;

use super::{
    CartesianState, KalmanConfig, KalmanFilter, Observer, attributable::cartesian_to_attributable,
};

/// Reference epoch of the scenarios, MJD TT.
pub(crate) const T0: f64 = 60_000.0;

/// Heliocentric gravitational parameter, AU³/day².
pub(crate) const MU_SUN: f64 = outfit::GAUSS_GRAV * outfit::GAUSS_GRAV;

/// One arcsecond, in radians.
pub(crate) const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);

/// An Earth-like observer: a circular orbit of 1 AU in the ecliptic plane,
/// at longitude 0 at [`T0`].
pub(crate) fn observer_at(epoch: f64) -> Observer {
    let n = MU_SUN.sqrt();
    let theta = n * (epoch - T0);
    Observer::new(
        Vector3::new(theta.cos(), theta.sin(), 0.0),
        n * Vector3::new(-theta.sin(), theta.cos(), 0.0),
    )
}

/// An object on a circular orbit of radius `a` AU, inclined by
/// `inclination` rad, crossing the x axis — opposition for
/// [`observer_at`] — at [`T0`].
pub(crate) fn circular_object(a: f64, inclination: f64) -> CartesianState {
    let speed = (MU_SUN / a).sqrt();
    CartesianState {
        pos: Vector3::new(a, 0.0, 0.0),
        vel: speed * Vector3::new(0.0, inclination.cos(), inclination.sin()),
    }
}

/// The default scenario's object: `a = 2.5` AU, 10° of inclination.
pub(crate) fn main_belt_object() -> CartesianState {
    circular_object(2.5, 10f64.to_radians())
}

/// The attributable state of `object` (its heliocentric state at the
/// emission epoch) seen by [`observer_at`] at `epoch`.
pub(crate) fn attributable_of(object: &CartesianState, epoch: f64) -> Vector6<f64> {
    let observer = observer_at(epoch);
    cartesian_to_attributable(object, &observer.position, &observer.velocity)
}

/// A filter at [`T0`] on `object`'s attributable state, with `covariance`.
pub(crate) fn filter_on(object: &CartesianState, covariance: Matrix6<f64>) -> KalmanFilter {
    KalmanFilter::new(attributable_of(object, T0), covariance, T0, observer_at(T0))
}

/// A diagonal covariance of 1-σ `sigmas`.
pub(crate) fn diagonal(sigmas: [f64; 6]) -> Matrix6<f64> {
    Matrix6::from_diagonal(&Vector6::from(sigmas.map(|s| s * s)))
}

/// A moderate covariance for a main-belt filter: 1″ on the angles,
/// 1″/day on the rates, 0.02 AU on `ρ`, 1e-4 AU/day on `ρ̇`.
pub(crate) fn moderate_covariance() -> Matrix6<f64> {
    diagonal([ARCSEC, ARCSEC, ARCSEC, ARCSEC, 0.02, 1e-4])
}

/// The true sky position of `truth` (a filter used as the truth: its own
/// two-body prediction) at `epoch`, seen from [`observer_at`].
pub(crate) fn true_sky_position(
    truth: &KalmanFilter,
    config: &KalmanConfig,
    epoch: f64,
) -> (f64, f64) {
    let at = truth
        .predict(config, epoch, &observer_at(epoch))
        .expect("the truth propagates");
    (at.state()[0], at.state()[1])
}

/// A measurement of `(ra, dec)` with Gaussian noise of 1-σ `sigma` rad on
/// each angle, and that `sigma` as its declared error.
pub(crate) fn noisy_measurement(ra: f64, dec: f64, sigma: f64, noise: &mut Gaussian) -> EquCoord {
    EquCoord::new(
        (ra + sigma * noise.sample()).rem_euclid(std::f64::consts::TAU),
        sigma,
        dec + sigma * noise.sample(),
        sigma,
    )
}

/// Seeded standard normal generator (SplitMix64, Box–Muller): no external
/// dependency, the same sequence on every platform.
pub(crate) struct Gaussian {
    state: u64,
    spare: Option<f64>,
}

impl Gaussian {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    /// Uniform in `(0, 1]`.
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    /// A standard normal sample.
    pub(crate) fn sample(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// A sample of `N(0, covariance)`.
    pub(crate) fn sample_from(&mut self, covariance: &Matrix6<f64>) -> Vector6<f64> {
        let factor = covariance
            .cholesky()
            .expect("a positive definite covariance")
            .l();
        let unit = Vector6::from_fn(|_, _| self.sample());
        factor * unit
    }
}

/// Smallest eigenvalue of the symmetric part of `m`, relative to its
/// largest in absolute value: `≥ −tol` for a positive semi-definite matrix
/// up to round-off.
pub(crate) fn relative_min_eigenvalue(m: &Matrix6<f64>) -> f64 {
    let symmetric = (m + m.transpose()) * 0.5;
    let eigenvalues = symmetric.symmetric_eigenvalues();
    eigenvalues.min() / eigenvalues.amax()
}

/// Largest asymmetry `|m − mᵀ|`, relative to the largest entry of `m`.
pub(crate) fn relative_asymmetry(m: &Matrix6<f64>) -> f64 {
    (m - m.transpose()).amax() / m.amax()
}
