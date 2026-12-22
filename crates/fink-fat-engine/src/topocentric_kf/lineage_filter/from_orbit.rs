//! A lineage filter started from an orbit.
//!
//! The seeding's Gauss fit gives an orbit, not a covariance. The filter
//! starts at the first detection of the orbit's arc with the orbit's state
//! as mean and a loose diagonal prior ([`OrbitPrior`]), then takes every
//! other detection of the arc through the same code as the tracking
//! ([`LineageFilter::predict_to`], [`LineageFilter::branch_with`], χ² gate
//! included). The covariance is built on the real arc before the tracking
//! takes over, and the filter comes out at the epoch of the last detection,
//! every detection of the arc in its track history.
//!
//! Tracklets of other nights within the arc can be taken in passing
//! ([`filter_from_orbit_with_backfill`]): the lineage then starts with the
//! detections the seeding's chain skipped, instead of losing them for good.
//!
//! Conventions (those of [`KFState`]): the attributable state holds the
//! *apparent* angles at the observation epoch `t`, and its Cartesian form is
//! the object's true heliocentric state at the emission epoch `t − ρ/c`,
//! ecliptic J2000. The orbit (ecliptic J2000) is therefore propagated to the
//! emission epoch, found by a fixed-point iteration on the light time.

use fink_fat_orbit::ObserverState;
use nalgebra::{Matrix6, Vector3, Vector6};
use outfit::{OrbitalElements, VLIGHT_AU, constants::ROT_EQUMJ2000_TO_ECLMJ2000};
use photom::observation_dataset::observation::Observation;
use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::FieldError,
        kalman_context::KalmanContext,
        kf_bank_config::KFBankConfig,
        units::{de_ang_speed_rad_per_day, de_angle_rad, de_speed_au_per_day},
        validate_helpers::{check_finite_nonneg, check_finite_positive},
    },
    seeding::sky::unit,
    topocentric_kf::{
        conversion::{CartesianState, cartesian_to_attributable},
        lineage_filter::{LineageFilter, Rejection},
        single_kalman::KFState,
    },
};

/// One arcsecond, in radians.
const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);
/// Light-time iterations.
const LIGHT_TIME_ITERATIONS: usize = 3;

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
    fn covariance(&self, attr: &Vector6<f64>) -> Matrix6<f64> {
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

/// Why an orbit could not start a lineage filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FromOrbitError {
    /// The arc has no detection.
    #[error("the arc has no detection")]
    EmptyArc,
    /// The orbit has no equinoctial form (unbound or degenerate).
    #[error("the orbit has no equinoctial form")]
    Unbound,
    /// A propagation or a Kalman update failed, or gave a non-finite state.
    #[error("a propagation or an update failed")]
    Numerical,
    /// A detection of the arc fell outside the filter's gate.
    #[error("detection {index} of the arc is outside the filter's gate")]
    Gated {
        /// Rank of the detection in the arc.
        index: usize,
    },
}

/// One detection of an arc, with the observer's heliocentric state at its
/// epoch (equatorial mean J2000, as the seeding's geometry gives it).
pub type ArcDetection<'o> = (&'o Observation, ObserverState);

/// The tracklets of one night that a starting filter may take in passing,
/// besides the detections of its arc: at most one of them is taken (see
/// [`filter_from_orbit_with_backfill`]).
#[derive(Clone, Debug, Default)]
pub struct BackfillNight<'o> {
    /// The candidate tracklets, each its detections sorted by epoch.
    pub tracklets: Vec<Vec<ArcDetection<'o>>>,
}

impl BackfillNight<'_> {
    /// Epoch of the night's earliest detection, MJD (TT); `+∞` for a night
    /// without detection.
    fn first_epoch(&self) -> f64 {
        self.tracklets
            .iter()
            .filter_map(|t| t.first())
            .map(|(obs, _)| obs.mjd_tt())
            .fold(f64::INFINITY, f64::min)
    }
}

/// A filter started from an orbit, and the tracklets it took in passing.
#[derive(Clone)]
pub struct BackfilledFilter<'s, 'c> {
    /// The filter at the epoch of the last detection taken.
    pub filter: LineageFilter<'s, 'c>,
    /// `(night, tracklet)` ranks, in the `backfill` argument, of the
    /// tracklets taken, by increasing night.
    pub taken: Vec<(usize, usize)>,
}

/// Heliocentric state of the observer, equatorial → ecliptic J2000.
fn ecliptic(state: &ObserverState) -> (Vector3<f64>, Vector3<f64>) {
    (
        ROT_EQUMJ2000_TO_ECLMJ2000 * state.position,
        ROT_EQUMJ2000_TO_ECLMJ2000 * state.velocity,
    )
}

/// Start a lineage filter from `orbit` and filter it through the arc's
/// detections.
///
/// [`filter_from_orbit_with_backfill`] without any tracklet to take in
/// passing.
///
/// # Arguments
///
/// - `orbit` — the orbit, ecliptic J2000.
/// - `arc` — the detections, sorted by epoch, each with the observer's
///   heliocentric state at its epoch (equatorial mean J2000, as the
///   seeding's geometry gives it).
/// - `context`, `config` — the Kalman context and the filter's settings.
/// - `prior` — the width of the prior around the orbit's state.
///
/// # Returns
///
/// The filter at the epoch of the last detection, every detection in its
/// track history.
///
/// # Errors
///
/// [`FromOrbitError`]: no detection, an unbound orbit, a failed
/// propagation or update, or a detection out of the gate.
pub fn filter_from_orbit<'s, 'c>(
    orbit: &OrbitalElements,
    arc: &[ArcDetection<'_>],
    context: &'s KalmanContext,
    config: &'c KFBankConfig,
    prior: &OrbitPrior,
) -> Result<LineageFilter<'s, 'c>, FromOrbitError> {
    filter_from_orbit_with_backfill(orbit, arc, &[], context, config, prior).map(|f| f.filter)
}

/// Start a lineage filter from `orbit`, filter it through the arc's
/// detections, and take in passing the tracklets of other nights that fit.
///
/// The arc's detections are mandatory: one out of the gate is an error.
/// Each backfill night is visited in time order, between the arc's
/// detections: every candidate tracklet is tried from the same filter
/// (prediction, χ² gate and update of each of its detections, as in the
/// tracking); those with a detection out of the gate drop out, and the one
/// of highest predictive log-likelihood (summed over its detections) is
/// taken. A night before the arc's first detection is skipped: the filter
/// only moves forward.
///
/// # Arguments
///
/// - `orbit` — the orbit, ecliptic J2000.
/// - `arc` — the mandatory detections, sorted by epoch.
/// - `backfill` — the optional nights, sorted by epoch, none sharing a night
///   with `arc`.
/// - `context`, `config` — the Kalman context and the filter's settings.
/// - `prior` — the width of the prior around the orbit's state.
///
/// # Returns
///
/// The filter at the epoch of the last detection taken, every detection
/// taken in its track history, and the tracklets taken.
///
/// # Errors
///
/// [`FromOrbitError`]: no detection, an unbound orbit, a failed
/// propagation or update, or a detection of `arc` out of the gate.
pub fn filter_from_orbit_with_backfill<'s, 'c>(
    orbit: &OrbitalElements,
    arc: &[ArcDetection<'_>],
    backfill: &[BackfillNight<'_>],
    context: &'s KalmanContext,
    config: &'c KFBankConfig,
    prior: &OrbitPrior,
) -> Result<BackfilledFilter<'s, 'c>, FromOrbitError> {
    let (&(first, ref first_state), rest) = arc.split_first().ok_or(FromOrbitError::EmptyArc)?;
    let epoch = first.mjd_tt();
    let (r_obs, v_obs) = ecliptic(first_state);
    let attr = attributable(orbit, epoch, &r_obs, &v_obs)?;
    let kf = KFState {
        state: attr,
        covariance: prior.covariance(&attr),
        epoch,
        r_obs,
        v_obs,
        universal_anomaly: None,
        kalman_gain: None,
        nis_ema: None,
        shared_ctx: context,
    };
    let mut filter = LineageFilter::new(kf, config, *first.id());
    let mut taken = Vec::new();
    // Nights before the first detection cannot be reached going forward.
    let mut nights = backfill
        .iter()
        .enumerate()
        .skip_while(|(_, night)| night.first_epoch() <= epoch)
        .peekable();
    for (k, (observation, state)) in rest.iter().enumerate() {
        while let Some((rank, night)) =
            nights.next_if(|(_, night)| night.first_epoch() < observation.mjd_tt())
        {
            if let Some((best, updated)) = best_backfill_tracklet(&filter, night) {
                filter = updated;
                taken.push((rank, best));
            }
        }
        let (r, v) = ecliptic(state);
        let predicted = filter
            .predict_to(observation.mjd_tt(), r, v)
            .map_err(|_| FromOrbitError::Numerical)?;
        filter = match predicted.branch_with(observation) {
            Ok((updated, _)) => updated,
            Err(Rejection::Gated { .. }) => return Err(FromOrbitError::Gated { index: k + 1 }),
            Err(Rejection::Failed) => return Err(FromOrbitError::Numerical),
        };
    }
    for (rank, night) in nights {
        if let Some((best, updated)) = best_backfill_tracklet(&filter, night) {
            filter = updated;
            taken.push((rank, best));
        }
    }
    Ok(BackfilledFilter { filter, taken })
}

/// The tracklet of `night` that `filter` takes: the one of highest summed
/// predictive log-likelihood among those whose every detection passes the
/// gate, the lowest rank on a tie.
///
/// # Returns
///
/// Its rank in `night` and the filter updated through it; `None` when no
/// tracklet passes.
fn best_backfill_tracklet<'s, 'c>(
    filter: &LineageFilter<'s, 'c>,
    night: &BackfillNight<'_>,
) -> Option<(usize, LineageFilter<'s, 'c>)> {
    night
        .tracklets
        .iter()
        .enumerate()
        .filter_map(|(rank, tracklet)| {
            take_tracklet(filter, tracklet).map(|(updated, ln_l)| (rank, updated, ln_l))
        })
        // `max_by` keeps the last maximum: reversed, the lowest rank wins.
        .rev()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(rank, updated, _)| (rank, updated))
}

/// `filter` updated through every detection of `tracklet`, in order.
///
/// # Returns
///
/// The updated filter and the sum of the detections' predictive
/// log-likelihoods; `None` when a detection is out of the gate or a
/// propagation or update fails.
fn take_tracklet<'s, 'c>(
    filter: &LineageFilter<'s, 'c>,
    tracklet: &[ArcDetection<'_>],
) -> Option<(LineageFilter<'s, 'c>, f64)> {
    let mut ln_l = 0.0;
    let mut current = filter.clone();
    for (observation, state) in tracklet {
        let (r, v) = ecliptic(state);
        let predicted = current.predict_to(observation.mjd_tt(), r, v).ok()?;
        let (updated, likelihood) = predicted.branch_with(observation).ok()?;
        ln_l += likelihood.ln();
        current = updated;
    }
    Some((current, ln_l))
}

/// Sky direction (unit vector, equatorial J2000) and sky rate (rad/day) of
/// `orbit` seen by the observer at `epoch`, light time included.
///
/// # Arguments
///
/// - `orbit` — the orbit, ecliptic J2000.
/// - `epoch` — MJD (TT).
/// - `observer` — the observer's heliocentric state at `epoch`, equatorial
///   mean J2000.
///
/// # Errors
///
/// [`FromOrbitError::Unbound`] or [`FromOrbitError::Numerical`], as for
/// the start of a filter.
pub fn predicted_sky_motion(
    orbit: &OrbitalElements,
    epoch: f64,
    observer: &ObserverState,
) -> Result<(Vector3<f64>, f64), FromOrbitError> {
    let (r_obs, v_obs) = ecliptic(observer);
    let attr = attributable(orbit, epoch, &r_obs, &v_obs)?;
    let (ra, dec) = (attr[0], attr[1]);
    let rate = (attr[2] * dec.cos()).hypot(attr[3]);
    Ok((unit(ra, dec), rate))
}

/// Attributable state of `orbit` seen from `(r_obs, v_obs)` (ecliptic) at
/// `t` (MJD TT), with the light time.
fn attributable(
    orbit: &OrbitalElements,
    t: f64,
    r_obs: &Vector3<f64>,
    v_obs: &Vector3<f64>,
) -> Result<Vector6<f64>, FromOrbitError> {
    let elements = fink_fat_orbit::to_equinoctial(orbit).map_err(|_| FromOrbitError::Unbound)?;
    let mut light_time = 0.0;
    let mut cartesian = CartesianState {
        pos: Vector3::zeros(),
        vel: Vector3::zeros(),
    };
    for _ in 0..LIGHT_TIME_ITERATIONS {
        let (pos, vel, _) = elements
            .propagate_twobody(0.0, t - light_time - elements.reference_epoch, false)
            .map_err(|_| FromOrbitError::Numerical)?;
        cartesian = CartesianState { pos, vel };
        light_time = (pos - r_obs).norm() / VLIGHT_AU;
    }
    let attr = cartesian_to_attributable(&cartesian, r_obs, v_obs);
    if attr.iter().all(|x| x.is_finite()) {
        Ok(attr)
    } else {
        Err(FromOrbitError::Numerical)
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
