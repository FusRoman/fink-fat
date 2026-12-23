//! Starting a lineage filter: from an orbit and its arc (what the seeding
//! does), or from an already-associated arc (what the evaluation and the
//! explorer do with a known association).
//!
//! # From an orbit
//!
//! The seeding's Gauss fit gives an orbit, not a covariance.
//! [`filter_from_orbit`] starts the filter at the first detection of the
//! orbit's arc with the orbit's state as mean and a loose diagonal prior
//! ([`OrbitPrior`]), see [`KalmanFilter::from_orbit`]; then it takes every
//! other detection of the arc through the same code as the tracking
//! ([`LineageFilter::predict_to`], [`PredictedFilter::branch_with`], χ² gate
//! included). The covariance is built on the real arc before the tracking
//! takes over, and the filter comes out at the epoch of the last detection,
//! every detection of the arc in its track history.
//!
//! # From an arc
//!
//! The seeding finds its arcs by linking tracklets night by night, then fits
//! the three-night chains. Tools that follow a known association have the arc
//! already and need the filter the seeding would have started from it:
//! [`filter_from_first_nights`] takes every detection of the first
//! [`ARC_NIGHTS`] nights, fits them the seeding's way ([`fit_arc`]: error
//! model, batch correction, RMS cut), and starts the filter with
//! [`filter_from_orbit`].
//!
//! One difference with production remains: the seeding only fits nights
//! where the intra-night linking found a tracklet (two detections or more),
//! while this arc takes the first nights whatever their detection count.
//!
//! [`PredictedFilter::branch_with`]: super::lineage_filter::PredictedFilter::branch_with

use fink_fat_orbit::{ErrorModel, ObserverGeometry, ObserverState, OrbitError};
use outfit::{Gauss, OrbitalElements};
use photom::{NightId, observation_dataset::observation::Observation};

use crate::{
    engine_config::{kalman_context::KalmanContext, lineage_filter_config::LineageFilterConfig},
    kalman::{InitError, KalmanFilter, Observer, OrbitPrior},
    seeding::iod::{ArcFit, ChainFitter, IodConfig, fit_arc},
    tracking::lineage_filter::{FilterModel, LineageFilter, Rejection},
};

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

impl From<InitError> for FromOrbitError {
    fn from(error: InitError) -> Self {
        match error {
            InitError::Unbound => Self::Unbound,
            InitError::Numerical => Self::Numerical,
        }
    }
}

/// One detection of an arc, with the observer's heliocentric state at its
/// epoch (equatorial mean J2000, as the seeding's geometry gives it).
pub type ArcDetection<'o> = (&'o Observation, ObserverState);

/// Start a lineage filter from `orbit` and filter it through the arc's
/// detections.
///
/// # Arguments
///
/// - `orbit` — the orbit, ecliptic J2000.
/// - `arc` — the detections, sorted by epoch, each with the observer's
///   heliocentric state at its epoch (equatorial mean J2000, as the
///   seeding's geometry gives it).
/// - `model` — the Kalman tuning and the filter's settings.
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
pub fn filter_from_orbit(
    orbit: &OrbitalElements,
    arc: &[ArcDetection<'_>],
    model: FilterModel<'_>,
    prior: &OrbitPrior,
) -> Result<LineageFilter, FromOrbitError> {
    let (&(first, ref first_state), rest) = arc.split_first().ok_or(FromOrbitError::EmptyArc)?;
    let observer = Observer::from_equatorial(first_state);
    let kf = KalmanFilter::from_orbit(orbit, first.mjd_tt(), &observer, prior)?;
    let mut filter = LineageFilter::new(kf, *first.id());
    for (k, (observation, state)) in rest.iter().enumerate() {
        let observer = Observer::from_equatorial(state);
        let predicted = filter
            .predict_to(model.kalman, observation.mjd_tt(), &observer)
            .map_err(|_| FromOrbitError::Numerical)?;
        filter = match predicted.branch_with(model, observation) {
            Ok(updated) => updated,
            Err(Rejection::Gated { .. }) => return Err(FromOrbitError::Gated { index: k + 1 }),
            Err(Rejection::Failed) => return Err(FromOrbitError::Numerical),
        };
    }
    Ok(filter)
}

/// Nights of the arc: those of a seeding chain.
pub const ARC_NIGHTS: usize = 3;

/// A lineage filter started from the first nights of an arc.
pub struct ArcFilter {
    /// The filter, at the epoch of the arc's last detection.
    pub filter: LineageFilter,
    /// Number of leading detections of the trajectory the arc consumed.
    pub n_arc_detections: usize,
}

/// Why no filter could be started from an arc.
#[derive(Debug, thiserror::Error)]
pub enum FromArcError {
    /// The trajectory spans fewer than [`ARC_NIGHTS`] nights, or a
    /// detection has no night.
    #[error("the trajectory spans fewer than {ARC_NIGHTS} nights")]
    TooFewNights,
    /// The observer state of a detection could not be computed.
    #[error("observer geometry: {0}")]
    Geometry(#[from] OrbitError),
    /// The Gauss fit found no orbit.
    #[error("no Gauss orbit")]
    NoOrbit,
    /// The orbit's RMS is above the seeding's cut.
    #[error("Gauss orbit above the RMS cut (normalized RMS {normalized_rms})")]
    RmsCut {
        /// RMS of the normalized residuals.
        normalized_rms: f64,
    },
    /// The filter could not be started from the orbit.
    #[error("lineage filter: {0}")]
    Filter(#[from] FromOrbitError),
}

/// What the orbit determination of an arc needs: the seeding's Gauss
/// method, error model and settings.
#[derive(Clone, Copy, Debug)]
pub struct ArcOrbitDetermination<'a> {
    /// The Gauss method.
    pub gauss: &'a Gauss,
    /// The astrometric error model ([`IodConfig::build_error_model`]).
    pub error_model: &'a ErrorModel,
    /// The RMS cut and the filter's starting prior.
    pub iod: &'a IodConfig,
}

/// Start the lineage filter of `trajectory` from the detections of its
/// first [`ARC_NIGHTS`] nights.
///
/// # Arguments
///
/// - `trajectory` — the detections, sorted by epoch.
/// - `night_of` — the night of a detection; `None` when it has none.
/// - `orbit_determination` — the Gauss method, error model and settings of
///   the fit.
/// - `kalman_context`, `filter_config` — the Kalman context (ephemerides
///   for the geometry, Kalman tuning) and the filter's settings.
///
/// # Returns
///
/// The filter, and the number of leading detections it consumed.
///
/// # Errors
///
/// [`FromArcError`]: too few nights, a failed geometry, no orbit, an orbit
/// above the RMS cut, or a filter that could not be started.
pub fn filter_from_first_nights(
    trajectory: &[Observation],
    night_of: impl Fn(&Observation) -> Option<NightId>,
    orbit_determination: ArcOrbitDetermination<'_>,
    kalman_context: &KalmanContext,
    filter_config: &LineageFilterConfig,
) -> Result<ArcFilter, FromArcError> {
    let n_arc_detections = arc_len(trajectory, night_of)?;
    let arc = &trajectory[..n_arc_detections];

    let ephemerides = kalman_context.get_ephem();
    let mut geometry = ObserverGeometry::new();
    let references: Vec<&Observation> = arc.iter().collect();
    geometry.insert(&references, &ephemerides.jpl, &ephemerides.ut1_provider)?;

    let fitter = ChainFitter {
        gauss: orbit_determination.gauss,
        error_model: orbit_determination.error_model,
        geometry: &geometry,
        jpl: &ephemerides.jpl,
        max_normalized_rms: orbit_determination.iod.max_normalized_rms,
    };
    let orbit = match fit_arc(arc, &fitter) {
        ArcFit::NoOrbit => return Err(FromArcError::NoOrbit),
        ArcFit::RmsCut { normalized_rms } => return Err(FromArcError::RmsCut { normalized_rms }),
        ArcFit::Kept(fit) => fit.orbit,
    };

    let states = arc
        .iter()
        .map(|observation| Ok((observation, geometry.state(observation)?)))
        .collect::<Result<Vec<_>, OrbitError>>()?;
    let filter = filter_from_orbit(
        &orbit,
        &states,
        FilterModel::new(kalman_context, filter_config),
        &orbit_determination.iod.lineage_prior,
    )?;
    Ok(ArcFilter {
        filter,
        n_arc_detections,
    })
}

/// Number of leading detections of `trajectory` on its first
/// [`ARC_NIGHTS`] distinct nights. Pure.
///
/// # Errors
///
/// [`FromArcError::TooFewNights`] when the trajectory spans fewer nights,
/// or a detection has no night.
fn arc_len(
    trajectory: &[Observation],
    night_of: impl Fn(&Observation) -> Option<NightId>,
) -> Result<usize, FromArcError> {
    let mut nights: Vec<NightId> = Vec::with_capacity(ARC_NIGHTS);
    for (index, observation) in trajectory.iter().enumerate() {
        let night = night_of(observation).ok_or(FromArcError::TooFewNights)?;
        if nights.last() != Some(&night) {
            if nights.len() == ARC_NIGHTS {
                return Ok(index);
            }
            nights.push(night);
        }
    }
    if nights.len() == ARC_NIGHTS {
        Ok(trajectory.len())
    } else {
        Err(FromArcError::TooFewNights)
    }
}
