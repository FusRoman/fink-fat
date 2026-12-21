//! Observer geometry over a window of nights.
//!
//! Every fit, and every orbit model of the seeding, needs the heliocentric
//! state of the observer at each observation epoch. Computing it (JPL
//! ephemeris, UT1, Earth rotation) is far more expensive than using it, so it
//! is computed once per `(observatory, epoch)` and kept in an
//! [`outfit::OutfitCache`], keyed by observatory and epoch rather than by the
//! position of the observation in a dataset: observations kept from nights
//! whose datasets are gone, or from several datasets at once, all find their
//! state.
//!
//! [`ObserverGeometry`] wraps that cache for a sliding window: insert the
//! observations of a night when it arrives
//! ([`ObserverGeometry::insert`], which computes only the missing epochs),
//! drop the epochs that left the window ([`ObserverGeometry::retain`]).
//!
//! Only **MPC observatories** are supported: their definition does not depend
//! on a dataset, so the geometry can be rebuilt from bare observations (after
//! a restart, for instance).

use std::collections::HashSet;

use hifitime::ut1::Ut1Provider;
use nalgebra::Vector3;
use outfit::{JPLEphem, ObserverEpoch, OutfitCache};
use photom::{
    MJDTT,
    observation_dataset::{
        ObsDataset,
        observation::{Observation, ObservationInput},
    },
    observer::{dataset::ObserverId, error_model::ObsErrorModel},
};

use crate::error::OrbitError;

/// Heliocentric state of an observer at one epoch, equatorial mean J2000.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObserverState {
    /// Position, in au.
    pub position: Vector3<f64>,
    /// Velocity, in au/day.
    pub velocity: Vector3<f64>,
}

/// Observer states of every `(observatory, epoch)` inserted and not yet
/// dropped. See the [module documentation](self).
#[derive(Debug, Clone)]
pub struct ObserverGeometry {
    cache: OutfitCache,
}

impl Default for ObserverGeometry {
    fn default() -> Self {
        Self::new()
    }
}

impl ObserverGeometry {
    /// An empty geometry. Velocities are always cached: the seeding's orbit
    /// models need them.
    pub fn new() -> Self {
        Self {
            cache: OutfitCache::new(true),
        }
    }

    /// Number of `(observatory, epoch)` states held.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Whether no state is held.
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Compute the states of the observations' `(observatory, epoch)` that
    /// are not held yet.
    ///
    /// # Arguments
    ///
    /// - `observations` — any observations, from any datasets; each one must
    ///   have an MPC observatory code.
    /// - `jpl`, `ut1` — planetary ephemeris and UT1 table.
    ///
    /// # Returns
    ///
    /// The number of states computed (0 when every epoch was already held).
    ///
    /// # Errors
    ///
    /// - [`OrbitError::ObserverWithoutMpcCode`] for an observation without
    ///   an MPC code; nothing is inserted then.
    /// - [`OrbitError::Outfit`] if an ephemeris or UT1 lookup fails (an
    ///   epoch outside the tables); nothing is inserted then either.
    pub fn insert(
        &mut self,
        observations: &[&Observation],
        jpl: &JPLEphem,
        ut1: &Ut1Provider,
    ) -> Result<usize, OrbitError> {
        let mut missing: Vec<ObservationInput> = Vec::new();
        let mut seen: HashSet<ObserverEpoch> = HashSet::new();
        for &obs in observations {
            if !matches!(obs.observer_id(), Some(ObserverId::MpcCode(_))) {
                return Err(OrbitError::ObserverWithoutMpcCode(*obs.id()));
            }
            if self.cache.centric(obs).is_ok() {
                continue;
            }
            let key = ObserverEpoch::of(obs)?;
            if !seen.insert(key) {
                continue;
            }
            missing.push(ObservationInput {
                // Unique within this temporary dataset: one row per key.
                id: missing.len() as u64,
                equ_coord: *obs.equ_coord(),
                photometry: obs.photometry().clone(),
                mjd_tt: obs.mjd_tt(),
                observer: obs.observer_id().copied(),
            });
        }
        if missing.is_empty() {
            return Ok(0);
        }
        // The error model only lets the dataset resolve MPC observatories; it
        // plays no part in the geometry.
        let (dataset, _) = ObsDataset::empty()
            .with_error_model(ObsErrorModel::LSST)
            .push_observation(missing)
            .expect("ids are unique by construction");
        Ok(self.cache.insert_dataset(&dataset, jpl, ut1)?)
    }

    /// Keep only the states whose epoch satisfies `keep`, e.g. those of the
    /// nights still in the window.
    pub fn retain(&mut self, keep: impl FnMut(MJDTT) -> bool) {
        self.cache.retain_epochs(keep);
    }

    /// Heliocentric state of the observer of `observation` at its epoch.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Outfit`] (`ObservationNotCached`) if the observation's
    /// `(observatory, epoch)` was never inserted or was dropped.
    pub fn state(&self, observation: &Observation) -> Result<ObserverState, OrbitError> {
        let centric = self.cache.centric(observation)?;
        let velocity = centric
            .helio_velocity
            .expect("the geometry always caches velocities");
        Ok(ObserverState {
            position: centric.helio_position.map(|v| v.into_inner()),
            velocity: velocity.map(|v| v.into_inner()),
        })
    }

    /// The underlying Outfit cache, for Outfit's fitting functions.
    pub fn cache(&self) -> &OutfitCache {
        &self.cache
    }
}
