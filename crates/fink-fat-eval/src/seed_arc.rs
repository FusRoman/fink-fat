//! Start a known trajectory's lineage the way the seeding does: a Gauss
//! orbit of the detections of its first nights, then a lineage filter run
//! through them.
//!
//! Evaluation tools that follow one ground-truth trajectory through the
//! tracking (`mot_analysis`) need its lineage at the moment the seeding
//! would have created it. The production path links tracklets night by
//! night and fits the three-night chains; here the association is known,
//! so the arc is simply every detection of the trajectory's first
//! [`SEED_NIGHTS`] nights. The fit itself is the seeding's
//! ([`fit_arc`]: error model, batch correction, generator seed, RMS cut),
//! and so is the start of the filter ([`filter_from_orbit`]).
//!
//! One difference with production remains: the seeding only fits nights
//! where the intra-night linking found a tracklet (two detections or more),
//! while this arc takes the first nights whatever their detection count.

use ahash::AHashMap;
use fink_fat_engine::{
    engine_config::{kalman_context::KalmanContext, kf_bank_config::KFBankConfig},
    seeding::{
        SeedingContext,
        iod::{ArcFit, ChainFitter, fit_arc},
    },
    topocentric_kf::{
        branching::Branch,
        lineage_filter::from_orbit::{FromOrbitError, filter_from_orbit},
    },
};
use fink_fat_orbit::{ObserverGeometry, OrbitError};
use photom::{
    NightId,
    observation_dataset::{ObsId, observation::Observation},
};

/// Nights of the seed arc: those of a seeding chain.
pub const SEED_NIGHTS: usize = 3;

/// A trajectory's lineage, started from its seed arc.
pub struct SeededLineage<'s, 'c> {
    /// The root branch, its filter at the epoch of the arc's last detection.
    pub branch: Branch<'s, 'c>,
    /// Number of leading detections of the trajectory the arc consumed.
    pub n_seed_detections: usize,
}

/// Why a trajectory's lineage could not be started.
#[derive(Debug, thiserror::Error)]
pub enum SeedArcError {
    /// The trajectory spans fewer than [`SEED_NIGHTS`] nights, or a
    /// detection has no night.
    #[error("the trajectory spans fewer than {SEED_NIGHTS} nights")]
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

/// Start the lineage of a trajectory from the detections of its first
/// [`SEED_NIGHTS`] nights.
///
/// # Arguments
///
/// - `trajectory` — the trajectory's detections, sorted by epoch.
/// - `night_of` — the night of every detection.
/// - `seeding_context` — the seeding's settings (Gauss method, error model,
///   RMS cut, lineage prior).
/// - `kalman_context`, `bank_config` — the Kalman context and the filter's
///   settings.
///
/// # Returns
///
/// The root branch (lineage and branch ids 0, born at step 0), and the
/// number of leading detections it consumed.
///
/// # Errors
///
/// [`SeedArcError`]: too few nights, a failed geometry, no orbit, an orbit
/// above the RMS cut, or a filter that could not be started.
pub fn seed_from_first_nights<'s, 'c>(
    trajectory: &[Observation],
    night_of: &AHashMap<ObsId, NightId>,
    seeding_context: &SeedingContext,
    kalman_context: &'s KalmanContext,
    bank_config: &'c KFBankConfig,
) -> Result<SeededLineage<'s, 'c>, SeedArcError> {
    let n_seed_detections = seed_arc_len(trajectory, night_of)?;
    let arc = &trajectory[..n_seed_detections];

    let ephemerides = kalman_context.get_ephem();
    let mut geometry = ObserverGeometry::new();
    let references: Vec<&Observation> = arc.iter().collect();
    geometry.insert(&references, &ephemerides.jpl, &ephemerides.ut1_provider)?;

    let iod = &seeding_context.config().iod;
    let fitter = ChainFitter {
        gauss: seeding_context.gauss(),
        error_model: seeding_context.error_model(),
        geometry: &geometry,
        jpl: &ephemerides.jpl,
        max_normalized_rms: iod.max_normalized_rms,
    };
    let orbit = match fit_arc(arc, &fitter) {
        ArcFit::NoOrbit => return Err(SeedArcError::NoOrbit),
        ArcFit::RmsCut { normalized_rms } => return Err(SeedArcError::RmsCut { normalized_rms }),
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
        bank_config,
        &iod.lineage_prior,
    )?;
    Ok(SeededLineage {
        branch: Branch::from_seed_orbit(filter, 0, 0, 0, SEED_NIGHTS),
        n_seed_detections,
    })
}

/// Number of leading detections of `trajectory` on its first
/// [`SEED_NIGHTS`] distinct nights.
///
/// # Errors
///
/// [`SeedArcError::TooFewNights`] when the trajectory spans fewer nights,
/// or a detection is missing from `night_of`.
fn seed_arc_len(
    trajectory: &[Observation],
    night_of: &AHashMap<ObsId, NightId>,
) -> Result<usize, SeedArcError> {
    let mut nights: Vec<NightId> = Vec::with_capacity(SEED_NIGHTS);
    for (index, observation) in trajectory.iter().enumerate() {
        let night = *night_of
            .get(observation.id())
            .ok_or(SeedArcError::TooFewNights)?;
        if nights.last() != Some(&night) {
            if nights.len() == SEED_NIGHTS {
                return Ok(index);
            }
            nights.push(night);
        }
    }
    if nights.len() == SEED_NIGHTS {
        Ok(trajectory.len())
    } else {
        Err(SeedArcError::TooFewNights)
    }
}
