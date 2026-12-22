//! A lineage filter started from an already-associated arc, the way the
//! seeding starts one.
//!
//! The seeding finds its arcs by linking tracklets night by night, then
//! fits the three-night chains. Tools that follow a known association (the
//! evaluation against ground truth, the explorer's replay of a lineage)
//! have the arc already and need the filter the seeding would have started
//! from it: the arc is every detection of its first [`ARC_NIGHTS`] nights,
//! the fit is the seeding's ([`fit_arc`]: error model, batch correction,
//! RMS cut), and so is the start of the filter ([`filter_from_orbit`]).
//!
//! One difference with production remains: the seeding only fits nights
//! where the intra-night linking found a tracklet (two detections or more),
//! while this arc takes the first nights whatever their detection count.

use fink_fat_orbit::{ErrorModel, ObserverGeometry, OrbitError};
use outfit::Gauss;
use photom::{NightId, observation_dataset::observation::Observation};

use crate::{
    engine_config::{kalman_context::KalmanContext, lineage_filter_config::LineageFilterConfig},
    seeding::iod::{ArcFit, ChainFitter, IodConfig, fit_arc},
    topocentric_kf::lineage_filter::{
        LineageFilter,
        from_orbit::{FromOrbitError, filter_from_orbit},
    },
};

/// Nights of the arc: those of a seeding chain.
pub const ARC_NIGHTS: usize = 3;

/// A lineage filter started from the first nights of an arc.
pub struct ArcFilter<'s, 'c> {
    /// The filter, at the epoch of the arc's last detection.
    pub filter: LineageFilter<'s, 'c>,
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
/// - `kalman_context`, `filter_config` — the Kalman context and the filter's
///   settings.
///
/// # Returns
///
/// The filter, and the number of leading detections it consumed.
///
/// # Errors
///
/// [`FromArcError`]: too few nights, a failed geometry, no orbit, an orbit
/// above the RMS cut, or a filter that could not be started.
pub fn filter_from_first_nights<'s, 'c>(
    trajectory: &[Observation],
    night_of: impl Fn(&Observation) -> Option<NightId>,
    orbit_determination: ArcOrbitDetermination<'_>,
    kalman_context: &'s KalmanContext,
    filter_config: &'c LineageFilterConfig,
) -> Result<ArcFilter<'s, 'c>, FromArcError> {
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
        kalman_context,
        filter_config,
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
