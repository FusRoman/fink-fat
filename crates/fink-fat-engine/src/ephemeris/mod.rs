//! Observer positions: the heliocentric state of the site of an
//! observation, from the JPL ephemeris and the UT1 table.
//!
//! [`EphemState`] holds the loaded ephemeris and UT1 data and gives the
//! [`Observer`] of an observing site at an epoch, the input the
//! [`KalmanFilter`](crate::kalman::KalmanFilter) is predicted with. [`ut1`]
//! parses the UT1 files and says how old a copy may be.

pub mod ut1;

use hifitime::ut1::Ut1Provider;
use outfit::{
    JPLEphem, OutfitError,
    cache::{
        observer_centric_cache::ObserverCentricCache, observer_fixed_cache::ObserverFixedCache,
    },
    constants::ROT_EQUMJ2000_TO_ECLMJ2000,
};

use crate::kalman::Observer;
use photom::{
    MJDTT,
    observation_dataset::{ObsDataset, observation::Observation},
    observer::Observer as Site,
};

/// The observing site of `obs`, as registered in `obs_dataset`.
///
/// # Errors
///
/// [`OutfitError::ObserverIdIsNone`] when `obs` has no observer.
pub fn get_observer<'a>(
    obs_dataset: &'a ObsDataset,
    obs: &Observation,
) -> Result<&'a Site, OutfitError> {
    obs_dataset
        .get_observer(*obs.id())
        .ok_or_else(|| OutfitError::ObserverIdIsNone(*obs.id()))
}

/// Heliocentric position and velocity of `observer` at `obs_time`
/// (equatorial J2000), through outfit's observer caches.
fn new_centric_cache(
    observer: &Site,
    jpl: &JPLEphem,
    ut1_provider: &Ut1Provider,
    obs_time: MJDTT,
) -> Result<ObserverCentricCache, OutfitError> {
    let observer_fixed_cache = ObserverFixedCache::new(observer)?;
    ObserverCentricCache::new(jpl, ut1_provider, obs_time, &observer_fixed_cache, true)
}

/// Planetary ephemeris and UT1 data, from which observer positions are
/// computed.
///
/// Both come from files the JPL publishes; the engine never fetches them.
/// `fink_fat_io::ephem::load_state` downloads and caches them, and the UT1
/// text is checked by [`ut1::parse`].
#[derive(Debug)]
pub struct EphemState {
    /// Planetary ephemeris (with the main-belt asteroid perturbers).
    pub jpl: JPLEphem,
    /// UT1 − TAI table of the JPL's EOP2 file.
    pub ut1_provider: Ut1Provider,
}

impl EphemState {
    /// State over an already loaded ephemeris and UT1 table.
    pub fn new(jpl: JPLEphem, ut1_provider: Ut1Provider) -> Self {
        Self { jpl, ut1_provider }
    }

    /// Heliocentric state of `observer` at `obs_time` (MJD TT), in the
    /// ecliptic J2000 frame of the Kalman filter.
    ///
    /// # Errors
    ///
    /// The [`OutfitError`] of the ephemeris or of the UT1 lookup.
    pub fn helio_observer_state(
        &self,
        observer: &Site,
        obs_time: MJDTT,
    ) -> Result<Observer, OutfitError> {
        let cache = new_centric_cache(observer, &self.jpl, &self.ut1_provider, obs_time)?;

        // unwrap is safe because we always compute the velocity in new_centric_cache
        // (cache_velocity: bool is set to true in the code)
        let vel = cache.helio_velocity.unwrap();

        Ok(Observer::new(
            ROT_EQUMJ2000_TO_ECLMJ2000 * cache.helio_position.map(|v| v.into_inner()),
            ROT_EQUMJ2000_TO_ECLMJ2000 * vel.map(|v| v.into_inner()),
        ))
    }
}
