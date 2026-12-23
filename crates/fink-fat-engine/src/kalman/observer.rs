//! The observer the filter's attributable state is measured from.

use fink_fat_orbit::ObserverState;
use nalgebra::Vector3;
use outfit::constants::ROT_EQUMJ2000_TO_ECLMJ2000;

/// Heliocentric state of the observer at one epoch, **ecliptic mean J2000**
/// (the working frame of the filter).
///
/// The filter's attributable state `(α, δ, α̇, δ̇, ρ, ρ̇)` is topocentric: it
/// only means something together with the observer it is seen from. Every
/// [`KalmanFilter`](super::KalmanFilter) carries the observer of its epoch,
/// and [`KalmanFilter::predict`](super::KalmanFilter::predict) takes the
/// observer of the target epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    /// Heliocentric position, AU.
    pub position: Vector3<f64>,
    /// Heliocentric velocity, AU/day.
    pub velocity: Vector3<f64>,
}

impl Observer {
    /// The observer at `position` (AU) and `velocity` (AU/day),
    /// heliocentric ecliptic J2000.
    pub fn new(position: Vector3<f64>, velocity: Vector3<f64>) -> Self {
        Self { position, velocity }
    }

    /// The observer from a heliocentric state in **equatorial** mean J2000
    /// axes (the frame of [`fink_fat_orbit::ObserverGeometry`] and of the
    /// seeding), rotated to ecliptic J2000.
    pub fn from_equatorial(state: &ObserverState) -> Self {
        Self {
            position: ROT_EQUMJ2000_TO_ECLMJ2000 * state.position,
            velocity: ROT_EQUMJ2000_TO_ECLMJ2000 * state.velocity,
        }
    }
}
