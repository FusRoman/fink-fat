//! A topocentric Kalman filter for following one solar-system object.
//!
//! The filter estimates the object's attributable state
//! `(α, δ, α̇, δ̇, ρ, ρ̇)` — the sky position and rate it is measured in, plus
//! its topocentric range and range rate — from successive astrometric
//! measurements `(α, δ)`. Between measurements it follows two-body
//! heliocentric motion, light time included, with a process noise and an
//! adaptive inflation that absorb the unmodelled perturbations.
//!
//! It is self-contained: it needs an orbit to start from, the observer's
//! heliocentric state at every epoch, and the measurements. It knows nothing
//! of the multi-hypothesis tracking built on it (see
//! [`tracking`](crate::tracking)), nor of where the observer's state comes
//! from (see [`ephemeris`](crate::ephemeris)).
//!
//! # Usage
//!
//! ```no_run
//! use fink_fat_engine::kalman::{KalmanConfig, KalmanFilter, Observer, OrbitPrior};
//! # fn run(
//! #     orbit: &outfit::OrbitalElements,
//! #     observers: &[(f64, Observer)],
//! #     measurements: &[photom::coordinates::equatorial::EquCoord],
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! let config = KalmanConfig::default();
//! // The orbit's state at the first epoch, with a loose prior around it.
//! let (t0, observer_t0) = observers[0];
//! let mut filter = KalmanFilter::from_orbit(orbit, t0, &observer_t0, &OrbitPrior::default())?;
//! for (&(epoch, observer), z) in observers.iter().zip(measurements).skip(1) {
//!     // 1. Carry the filter to the measurement's epoch.
//!     let predicted = filter.predict(&config, epoch, &observer)?;
//!     // 2. Compare the measurement with the prediction.
//!     let Some(innovation) = predicted.innovation(&config, z) else { continue };
//!     // 3. Gate (χ² with 2 degrees of freedom), then fold it in.
//!     filter = if innovation.d2() <= 23.0 {
//!         predicted.update(&config, &innovation)
//!     } else {
//!         predicted
//!     };
//! }
//! println!("{}", filter.to_orbit());
//! # Ok(())
//! # }
//! ```
//!
//! # Layout
//!
//! * [`filter`]: [`KalmanFilter`], the state and its predict / innovation /
//!   update cycle, and its snapshot;
//! * [`init`]: starting a filter from an orbit, [`OrbitPrior`];
//! * [`predict`]: two-body prediction with light time, process noise and
//!   adaptive inflation;
//! * [`innovation`]: [`Innovation`], the gate statistic and what the update
//!   consumes;
//! * [`update`]: the Joseph-form measurement update;
//! * [`attributable`]: attributable ↔ heliocentric Cartesian conversions;
//! * [`sky`]: 2 × 2 sky covariances, [`SkyGaussian`];
//! * [`config`]: [`KalmanConfig`], the tuning;
//! * [`observer`], [`constants`].
//!
//! # Reference
//!
//! Milani, A. et al. (2007), *Orbit determination with topocentric
//! corrections*, Celestial Mechanics and Dynamical Astronomy.

pub mod attributable;
pub mod config;
pub mod constants;
mod display;
pub mod filter;
pub mod init;
pub mod innovation;
pub(crate) mod light_time;
pub mod observer;
pub mod predict;
pub mod sky;
pub mod update;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;

pub use attributable::CartesianState;
pub use config::KalmanConfig;
pub use filter::{KalmanFilter, KalmanFilterSnapshot};
pub use init::{InitError, OrbitPrior};
pub use innovation::Innovation;
pub use observer::Observer;
pub use predict::PredictError;
pub use sky::SkyGaussian;
