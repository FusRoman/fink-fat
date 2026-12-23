//! Starting a filter from an orbit.
//!
//! An orbit (from a Gauss fit, a catalogue, …) gives a state but no
//! covariance. [`KalmanFilter::from_orbit`] takes the orbit's attributable
//! state at one epoch, seen from the observer of that epoch, as the mean, and
//! a loose diagonal prior around it ([`OrbitPrior`]) as the covariance. The
//! filter then learns its real covariance from the measurements it is
//! updated with.
//!
//! Conventions (those of [`KalmanFilter`]): the attributable state holds the
//! *apparent* angles at the epoch `t`, and its Cartesian form is the object's
//! true heliocentric state at the emission epoch `t − ρ/c`, ecliptic J2000.
//! The orbit (ecliptic J2000) is therefore propagated to the emission epoch,
//! found by a fixed-point iteration on the light time.

use nalgebra::{Matrix6, Vector3, Vector6};
use outfit::OrbitalElements;
use serde::{Deserialize, Serialize};

use super::{
    attributable::{CartesianState, cartesian_to_attributable},
    filter::KalmanFilter,
    light_time::{LIGHT_TIME_MAX_ITERS, LIGHT_TIME_TAU_TOL_DAYS, refine_light_time_tau},
    observer::Observer,
};
use crate::{
    engine_config::{
        Validate,
        error::FieldError,
        units::{de_ang_speed_rad_per_day, de_angle_rad, de_speed_au_per_day},
        validate_helpers::{check_finite_nonneg, check_finite_positive},
    },
    seeding::sky::ARCSEC,
};

/// Why an orbit could not start a filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InitError {
    /// The orbit has no equinoctial form (unbound or degenerate).
    #[error("the orbit has no equinoctial form")]
    Unbound,
    /// The two-body propagation failed, or gave a non-finite state.
    #[error("the orbit could not be propagated to the epoch")]
    Numerical,
}

impl KalmanFilter {
    /// The filter of `orbit` (ecliptic J2000) at `epoch` (MJD TT), seen from
    /// `observer` (its heliocentric state at `epoch`), with the covariance
    /// `prior` (see the [module doc](self)).
    ///
    /// # Errors
    /// [`InitError`]: an unbound orbit, or a failed propagation.
    pub fn from_orbit(
        orbit: &OrbitalElements,
        epoch: f64,
        observer: &Observer,
        prior: &OrbitPrior,
    ) -> Result<Self, InitError> {
        let attr = attributable(orbit, epoch, &observer.position, &observer.velocity)?;
        Ok(Self::new(attr, prior.covariance(&attr), epoch, *observer))
    }
}

/// Width of the prior around the orbit's state, by component.
///
/// The defaults are those of the end-to-end validation of the seeding
/// prototype (2″, 10 % of the rate + 60″/day, 20 % of `ρ`, 20 % of `|ρ̇|`
/// + 0.001 au/day).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrbitPrior {
    /// 1σ of the sky position, rad.
    #[serde(deserialize_with = "de_angle_rad")]
    pub position: f64,
    /// 1σ of the sky rate, as a fraction of the rate…
    pub rate_fraction: f64,
    /// …plus this, rad/day.
    #[serde(deserialize_with = "de_ang_speed_rad_per_day")]
    pub rate_floor: f64,
    /// 1σ of `ρ`, as a fraction of `ρ`.
    pub rho_fraction: f64,
    /// 1σ of `ρ̇`, as a fraction of `|ρ̇|`…
    pub rho_dot_fraction: f64,
    /// …plus this, au/day.
    #[serde(deserialize_with = "de_speed_au_per_day")]
    pub rho_dot_floor: f64,
}

impl Default for OrbitPrior {
    fn default() -> Self {
        Self {
            position: 2.0 * ARCSEC,
            rate_fraction: 0.1,
            rate_floor: 60.0 * ARCSEC,
            rho_fraction: 0.2,
            rho_dot_fraction: 0.2,
            rho_dot_floor: 1e-3,
        }
    }
}

impl OrbitPrior {
    /// The diagonal covariance around the attributable state `attr`.
    pub fn covariance(&self, attr: &Vector6<f64>) -> Matrix6<f64> {
        let cos_dec = attr[1].cos();
        let rate = (attr[2] * cos_dec).hypot(attr[3]);
        let s_rate = self.rate_fraction * rate + self.rate_floor;
        let s_rho = self.rho_fraction * attr[4];
        let s_rho_dot = self.rho_dot_fraction * attr[5].abs() + self.rho_dot_floor;
        Matrix6::from_diagonal(&Vector6::new(
            (self.position / cos_dec).powi(2),
            self.position.powi(2),
            (s_rate / cos_dec).powi(2),
            s_rate.powi(2),
            s_rho.powi(2),
            s_rho_dot.powi(2),
        ))
    }
}

impl Validate for OrbitPrior {
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();
        for (name, value, hint) in [
            ("position", self.position, "set an angle, e.g. \"2 arcsec\""),
            (
                "rho_fraction",
                self.rho_fraction,
                "set a fraction, e.g. 0.2",
            ),
        ] {
            errors.extend(check_finite_positive(name, value, hint));
        }
        for (name, value, hint) in [
            (
                "rate_fraction",
                self.rate_fraction,
                "set a fraction, e.g. 0.1",
            ),
            (
                "rate_floor",
                self.rate_floor,
                "set a rate, e.g. \"60 arcsec/day\"",
            ),
            (
                "rho_dot_fraction",
                self.rho_dot_fraction,
                "set a fraction, e.g. 0.2",
            ),
            (
                "rho_dot_floor",
                self.rho_dot_floor,
                "set a speed in au/day, e.g. 0.001",
            ),
        ] {
            errors.extend(check_finite_nonneg(name, value, hint));
        }
        if self.rate_fraction == 0.0 && self.rate_floor == 0.0 {
            errors.push(
                FieldError::new("rate_floor", "must be positive when rate_fraction is 0")
                    .with_hint("set a rate, e.g. \"60 arcsec/day\""),
            );
        }
        if self.rho_dot_fraction == 0.0 && self.rho_dot_floor == 0.0 {
            errors.push(
                FieldError::new(
                    "rho_dot_floor",
                    "must be positive when rho_dot_fraction is 0",
                )
                .with_hint("set a speed in au/day, e.g. 0.001"),
            );
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Attributable state of `orbit` seen from `(r_obs, v_obs)` (ecliptic) at
/// `t` (MJD TT): the object's state at the emission epoch `t − τ`, `τ` the
/// light time solved by the same fixed point as the prediction (the
/// crate-private `kalman::light_time`).
pub fn attributable(
    orbit: &OrbitalElements,
    t: f64,
    r_obs: &Vector3<f64>,
    v_obs: &Vector3<f64>,
) -> Result<Vector6<f64>, InitError> {
    let elements = fink_fat_orbit::to_equinoctial(orbit).map_err(|_| InitError::Unbound)?;
    let (_, cartesian) = refine_light_time_tau(
        |t_emit| {
            elements
                .propagate_twobody(0.0, t_emit - elements.reference_epoch, false)
                .map(|(pos, vel, _)| CartesianState { pos, vel })
                .map_err(|_| InitError::Numerical)
        },
        |state: &CartesianState| state.pos,
        *r_obs,
        t,
        0.0,
        LIGHT_TIME_MAX_ITERS,
        LIGHT_TIME_TAU_TOL_DAYS,
    )?;
    let attr = cartesian_to_attributable(&cartesian, r_obs, v_obs);
    if attr.iter().all(|x| x.is_finite()) {
        Ok(attr)
    } else {
        Err(InitError::Numerical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prior_validates_and_is_positive_definite() {
        let prior = OrbitPrior::default();
        assert!(prior.validate().is_ok());
        let attr = Vector6::new(1.0, 0.3, 0.01, -0.002, 2.0, 0.001);
        let p = prior.covariance(&attr);
        assert!(p.diagonal().iter().all(|&d| d > 0.0));
        assert!((p[(1, 1)].sqrt() - 2.0 * ARCSEC).abs() < 1e-15);
    }

    #[test]
    fn a_prior_without_any_rate_width_is_refused() {
        let prior = OrbitPrior {
            rate_fraction: 0.0,
            rate_floor: 0.0,
            ..OrbitPrior::default()
        };
        assert!(prior.validate().is_err());
    }
}
