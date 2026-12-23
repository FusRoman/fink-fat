//! Where the tracking gets the observer's state at a visit.
//!
//! Every prediction of a lineage's filter is made for one observer: its
//! heliocentric state at the visit's epoch. The tracking asks for it through
//! [`VisitEphemeris`], so the same session runs on the real site ephemeris
//! ([`SiteEphemeris`]: the JPL ephemeris and the observatory of the visit)
//! and on a synthetic observer in tests.

use photom::observation_dataset::{ObsDataset, observation::Observation};

use crate::{
    engine_config::kalman_context::KalmanContext, ephemeris::get_observer, kalman::Observer,
};

/// The observer's heliocentric state at a visit.
pub trait VisitEphemeris {
    /// Heliocentric state (ecliptic J2000) at `epoch` (MJD TT) of the
    /// observer that took `representative` — any observation of the visit:
    /// they share one exposure. `None` when it cannot be resolved.
    fn observer(&self, representative: &Observation, epoch: f64) -> Option<Observer>;
}

/// The observatory of each observation, through the JPL ephemeris and the
/// UT1 table of a [`KalmanContext`].
#[derive(Clone, Copy)]
pub struct SiteEphemeris<'a> {
    /// Resolves the observatory of an observation.
    pub obs_dataset: &'a ObsDataset,
    /// Planetary ephemeris and UT1.
    pub kalman_context: &'a KalmanContext,
}

impl<'a> SiteEphemeris<'a> {
    /// The ephemeris of the observatories of `obs_dataset`.
    pub fn new(obs_dataset: &'a ObsDataset, kalman_context: &'a KalmanContext) -> Self {
        Self {
            obs_dataset,
            kalman_context,
        }
    }

    /// [`VisitEphemeris::observer`], with the reason of a failure.
    ///
    /// # Errors
    ///
    /// An unknown observatory, or an epoch outside the ephemeris.
    pub fn try_observer(
        &self,
        representative: &Observation,
        epoch: f64,
    ) -> Result<Observer, outfit::OutfitError> {
        let site = get_observer(self.obs_dataset, representative)?;
        self.kalman_context
            .get_ephem()
            .helio_observer_state(site, epoch)
    }
}

impl VisitEphemeris for SiteEphemeris<'_> {
    fn observer(&self, representative: &Observation, epoch: f64) -> Option<Observer> {
        self.try_observer(representative, epoch).ok()
    }
}
