//! Observer heliocentric geometry of the observations of a trajectory
//! population, resolved once and reused by every replay of those
//! trajectories.

use ahash::AHashMap;
use fink_fat_engine::engine_config::kalman_context::KalmanContext;
use nalgebra::Vector3;
use photom::{
    TrajId,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};
use rayon::prelude::*;

use crate::obs_truth::materialize_contiguous_traj;

/// Observer heliocentric `(position, velocity)` at some epoch, in AU / AU per day.
type HelioGeometry = (Vector3<f64>, Vector3<f64>);

/// Precomputed `ObsId -> (r_obs, v_obs)` observer heliocentric geometry,
/// resolved once for every observation of a trajectory population.
///
/// The geometry depends only on the observation, its observer and the
/// ephemerides — never on a tunable parameter — so one cache serves a whole
/// run. Building it up front turns a repeated ephemeris lookup (observer
/// cache, JPL interpolation, light-time correction, see
/// [`fink_fat_engine::topocentric_kf::observer_state::EphemState::helio_observer_state`])
/// into one O(1) map lookup per step.
pub struct ObserverGeometryCache(AHashMap<ObsId, HelioGeometry>);

impl ObserverGeometryCache {
    /// Resolve the geometry of every observation belonging to `traj_ids`,
    /// once, in parallel. Observations whose observer or ephemeris lookup
    /// fails are left out: [`Self::get`] resolves those directly.
    pub fn build(obs_dataset: &ObsDataset, context: &KalmanContext, traj_ids: &[TrajId]) -> Self {
        let entries: Vec<(ObsId, HelioGeometry)> = traj_ids
            .par_iter()
            .filter_map(|traj_id| materialize_contiguous_traj(obs_dataset, traj_id))
            .flat_map_iter(|traj| {
                traj.iter()
                    .filter_map(|obs| {
                        resolve_geometry(obs_dataset, context, obs).map(|g| (*obs.id(), g))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        Self(entries.into_iter().collect())
    }

    /// Cached geometry for `obs`, falling back to a direct (uncached)
    /// resolution on a miss; `None` when the observer or the ephemerides
    /// cannot be resolved.
    pub fn get(
        &self,
        obs_dataset: &ObsDataset,
        context: &KalmanContext,
        obs: &Observation,
    ) -> Option<HelioGeometry> {
        self.0
            .get(obs.id())
            .copied()
            .or_else(|| resolve_geometry(obs_dataset, context, obs))
    }
}

/// Resolve one observation's observer heliocentric geometry directly
/// (uncached): the primitive [`ObserverGeometryCache`] wraps.
fn resolve_geometry(
    obs_dataset: &ObsDataset,
    context: &KalmanContext,
    obs: &Observation,
) -> Option<HelioGeometry> {
    let observer = obs_dataset.get_observer(*obs.id())?;
    let helio_state = context
        .get_ephem()
        .helio_observer_state(observer, obs.mjd_tt())
        .ok()?;
    Some((helio_state.helio_cart_pos, helio_state.helio_cart_vel))
}
