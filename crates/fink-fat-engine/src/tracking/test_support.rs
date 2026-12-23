//! Offline fixtures for the tracking tests: detections, root branches and
//! lineage filters on the synthetic scenario of
//! [`kalman::test_support`](crate::kalman::test_support).

use photom::{
    coordinates::equatorial::EquCoord,
    observation_dataset::{
        ObsDataset, ObsId,
        observation::{Observation, ObservationInput},
    },
    photometry::{Filter, Photometry},
};

use crate::kalman::{
    KalmanFilter,
    test_support::{ARCSEC, filter_on, main_belt_object, moderate_covariance},
};

use super::{Branch, LineageFilter, branch_id::BranchId};

/// Astrometric 1-σ of the test detections, rad.
pub(crate) const DETECTION_SIGMA: f64 = 0.5 * ARCSEC;

/// A detection of id `id` at `(ra, dec)` rad (RA wrapped to `[0, 2π)`), epoch `mjd_tt`, magnitude
/// `magnitude` in `r`, with [`DETECTION_SIGMA`] on both angles.
pub(crate) fn detection(id: ObsId, ra: f64, dec: f64, mjd_tt: f64, magnitude: f64) -> Observation {
    detections(&[(id, ra, dec, mjd_tt, magnitude)])
        .pop()
        .expect("one detection pushed")
}

/// The detections `(id, ra, dec, mjd_tt, magnitude)` of one dataset (see
/// [`detection`]); ids must be unique.
pub(crate) fn detections(rows: &[(ObsId, f64, f64, f64, f64)]) -> Vec<Observation> {
    let inputs = rows
        .iter()
        .map(|&(id, ra, dec, mjd_tt, magnitude)| {
            ObservationInput::new(
                id,
                EquCoord::new(
                    ra.rem_euclid(std::f64::consts::TAU),
                    DETECTION_SIGMA,
                    dec,
                    DETECTION_SIGMA,
                ),
                Photometry {
                    magnitude,
                    error: 0.1,
                    filter: Filter::String("r".to_string()),
                },
                mjd_tt,
                None,
            )
        })
        .collect();
    let (dataset, indices) = ObsDataset::empty()
        .push_observation(inputs)
        .expect("unique ids");
    indices
        .into_iter()
        .map(|index| {
            dataset
                .get_obs_by_index(index)
                .expect("an index just pushed")
                .clone()
        })
        .collect()
}

/// The main-belt filter of the scenario, history `[first]`.
pub(crate) fn main_belt_lineage(first: ObsId) -> LineageFilter {
    LineageFilter::new(main_belt_filter(), first)
}

/// The main-belt Kalman filter of the scenario, at `T0`.
pub(crate) fn main_belt_filter() -> KalmanFilter {
    filter_on(&main_belt_object(), moderate_covariance())
}

/// A lineage root: `filter`, ids `lineage_id`, created and last updated at
/// night `step`, one real update on one night.
pub(crate) fn root_branch(filter: LineageFilter, lineage_id: u64, step: usize) -> Branch {
    Branch {
        filter,
        cumulative_llr: 0.0,
        lineage_id,
        parent_branch_id: lineage_id,
        branch_id: lineage_id,
        ancestor_at_scan_horizon: lineage_id,
        ancestor_creation_step: step,
        last_real_update_step: step,
        n_real_updates: 1,
        n_nights: 1,
        reactivated_at: None,
        lineage_designation: BranchId(format!("FFTEST{lineage_id}")),
    }
}
