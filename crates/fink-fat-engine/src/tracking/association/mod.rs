//! Association of one lineage with one visit: the core step of the tracking.
//!
//! [`associate`] takes one live branch and the alerts of one visit, and
//! returns the branches it spawns:
//!
//! ```text
//! branch ──predict_to──▶ predicted filter ──search_region──▶ SearchRegion
//!                                                               │
//!   visit's alert index ──find_candidates (cone, then χ² gate on─┘
//!                                     each detection's innovation)
//!                                     │
//!                       apply_candidate_filters (cascade)
//!                                     │
//!   per candidate: LLR (score) + branch_with_innovation (update)
//!                                     │
//!              ─▶ one branch per kept candidate + the null branch
//! ```
//!
//! Each detection's innovation (residual and `S = H P Hᵀ + R_eff`) is
//! computed once, in [`find_candidates`]: the gate, the likelihood the
//! cascade and the LLR use, and the Kalman update all share it.
//!
//! * [`region`]: the sky ellipse the candidates are looked for in;
//! * [`candidates`]: the cone query and the per-detection gate and
//!   likelihood;
//! * [`cascade`]: the post-gate filters (photometry, cross-track, relative
//!   likelihood, top-K);
//! * [`score`]: the log-likelihood ratios the branches are ranked with.
//!
//! Deliberately **not** here: the pre-filter that decides which lineages
//! are worth associating at a visit ([`prefilter`](super::prefilter)), the
//! per-lineage cap, N-scan and purge, and the discovery of new lineages
//! ([`session`](super::session)).
//!
//! # Why per visit, not per night
//!
//! A night is not one instant: at LSST cadence a single night holds
//! hundreds of distinct exposure epochs. A [`Visit`](super::visit::Visit) groups the
//! observations that share one epoch (see [`visit`](super::visit)); within
//! a visit, "predict once, branch on every candidate" is exact, since every
//! candidate shares that epoch.

pub mod candidates;
pub mod cascade;
pub mod region;
pub mod score;

use std::sync::atomic::{AtomicU64, Ordering};

use photom::{
    coordinates::equatorial::EquCoord,
    observation_dataset::{ObsId, observation::Observation},
};

use crate::{
    engine_config::{
        kalman_context::KalmanContext, main_config::EngineConfig,
        night_advance_params::NightAdvanceParams,
    },
    kalman::Observer,
    sky_index::{
        bucket::BucketIndex, clutter_density::local_clutter_density, healpix_binner::HealpixBinner,
    },
    tracking::{
        Branch, lineage_filter::FilterModel, photometry::detection_probability,
        session::OrchestrateEvent,
    },
};

use self::{
    candidates::find_candidates,
    cascade::apply_candidate_filters,
    score::{null_branch_llr_delta, observation_llr_delta, photometric_llr_delta},
};

/// Every setting of the per-visit tracking: the lineage filter's model and
/// the association, branching and pre-filter tuning.
#[derive(Clone, Copy, Debug)]
pub struct VisitSettings<'a> {
    /// Kalman tuning, gate, search region, photometric model.
    pub filter: FilterModel<'a>,
    /// Association, branching and pre-filter tuning.
    pub params: &'a NightAdvanceParams,
}

impl<'a> VisitSettings<'a> {
    /// The settings of `kalman_context`'s tuning and `engine_config`.
    pub fn new(kalman_context: &'a KalmanContext, engine_config: &'a EngineConfig) -> Self {
        Self {
            filter: FilterModel::new(kalman_context, &engine_config.lineage_filter),
            params: &engine_config.advance_params,
        }
    }
}

/// What [`associate`] made of one branch at one visit.
pub struct Association {
    /// One branch per candidate that passed every gate, then the null
    /// branch.
    pub branches: Vec<Branch>,
    /// The candidates the cascade kept, in order — gated by this branch,
    /// whether or not the update then accepted them.
    pub consumed: Vec<ObsId>,
}

/// Associate `lineage` with the visit: predict its filter once to the
/// visit's epoch, search its candidates, and spawn one observation branch
/// per match plus the mandatory null branch.
///
/// # Arguments
/// * `lineage` – The live branch to advance.
/// * `visit_bucket_index` – The visit's alerts, by cell.
/// * `epoch`, `observer` – The visit's epoch and the observer's state then.
/// * `settings` – Filter model and tuning.
/// * `spatial_binner` – Binner of `visit_bucket_index`.
/// * `next_branch_id` – Shared id source (one id per candidate tried, then
///   one for the null branch).
/// * `current_step` – Night index, recorded on the observation branches.
///
/// # Returns
/// `None` if the filter fails to propagate to the visit, or its search
/// region is degenerate (logged): the caller carries the lineage over
/// unchanged, the same as when no candidate is nearby.
#[allow(clippy::too_many_arguments)]
pub fn associate(
    lineage: &Branch,
    visit_bucket_index: &BucketIndex<&Observation>,
    epoch: f64,
    observer: &Observer,
    settings: VisitSettings<'_>,
    spatial_binner: &HealpixBinner,
    next_branch_id: &AtomicU64,
    current_step: usize,
) -> Option<Association> {
    let VisitSettings {
        filter: model,
        params,
    } = settings;
    let Some((predicted, search_region)) = lineage
        .filter
        .predict_to(model.kalman, epoch, observer)
        .ok()
        .and_then(|predicted| {
            let region = predicted.search_region(
                model.kalman,
                model.lineage,
                params.obs_noise.into(),
                params.radius_strategy,
            )?;
            Some((predicted, region))
        })
    else {
        OrchestrateEvent::LineagePropagationFailed {
            lineage_id: lineage.lineage_id,
        }
        .emit();
        return None;
    };

    let matches = find_candidates(
        &search_region,
        predicted.kf(),
        model.kalman,
        visit_bucket_index,
        spatial_binner,
        model.lineage.gate_chi2,
        params.likelihood_threshold,
    );

    let predicted_magnitude = predicted.predicted_apparent_magnitude(model.lineage);

    // Single per-visit clutter estimate at the region center, used only to
    // rank candidates in the top-K stage — cheaper than, and deliberately
    // distinct from, the per-candidate density each branch's LLR uses.
    let region_clutter_density = local_clutter_density(
        visit_bucket_index,
        spatial_binner,
        &EquCoord::new(
            search_region.center_ra(),
            0.0,
            search_region.center_dec(),
            0.0,
        ),
    );
    let kept = apply_candidate_filters(
        &search_region,
        predicted.kf(),
        predicted_magnitude,
        region_clutter_density,
        matches,
        params,
    );

    let mut branches = Vec::with_capacity(kept.len() + 1);
    let mut consumed = Vec::with_capacity(kept.len());
    for candidate in &kept {
        consumed.push(*candidate.observation.id());

        let clutter_density = local_clutter_density(
            visit_bucket_index,
            spatial_binner,
            candidate.observation.equ_coord(),
        );
        let llr_delta = observation_llr_delta(candidate.likelihood, clutter_density)
            + photometric_llr_delta(
                predicted_magnitude,
                candidate.observation.photometry().magnitude,
                params.photometric_sigma_mag,
            );

        // Gated in `find_candidates` on this very innovation: the update
        // reuses it.
        let filter =
            predicted.branch_with_innovation(model, candidate.observation, &candidate.innovation);
        branches.push(Branch::from_update(
            filter,
            lineage,
            llr_delta,
            next_branch_id.fetch_add(1, Ordering::Relaxed),
            current_step,
        ));
    }

    let p_detection = null_branch_detection_probability(
        predicted_magnitude,
        params.limiting_magnitude,
        params.completeness_width_mag,
    );
    branches.push(Branch::from_null(
        &predicted,
        lineage,
        null_branch_llr_delta(p_detection),
        next_branch_id.fetch_add(1, Ordering::Relaxed),
    ));

    Some(Association { branches, consumed })
}

/// Detection probability for the null branch, from the filter's predicted
/// apparent magnitude (see
/// [`PredictedFilter::predicted_apparent_magnitude`](crate::tracking::lineage_filter::PredictedFilter::predicted_apparent_magnitude)).
///
/// Falls back to `0.5` (neutral: neither favors nor penalizes the null
/// branch) when the filter has no magnitude history yet (`predicted_magnitude
/// == None`).
pub fn null_branch_detection_probability(
    predicted_magnitude: Option<f64>,
    limiting_magnitude: f64,
    completeness_width_mag: f64,
) -> f64 {
    const NO_HISTORY_FALLBACK_P_DETECTION: f64 = 0.5;

    let Some(predicted_magnitude) = predicted_magnitude else {
        return NO_HISTORY_FALLBACK_P_DETECTION;
    };

    detection_probability(
        predicted_magnitude,
        limiting_magnitude,
        completeness_width_mag,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::{
        engine_config::lineage_filter_config::LineageFilterConfig,
        kalman::{
            KalmanConfig,
            test_support::{ARCSEC, T0, observer_at},
        },
        sky_index::bucket::build_alert_bucket_index,
        tracking::test_support::{detections, main_belt_lineage, root_branch},
    };

    const NEXT: f64 = T0 + 1.0;
    const FIRST_ID: u64 = 1_000;

    /// Associate the scenario's root (lineage 5, history `[1]`) with a
    /// visit at `NEXT` holding detections at `offsets` (arcsec) from the
    /// prediction.
    fn associate_with(offsets: &[(f64, f64)]) -> (Branch, Association, u64) {
        let root = root_branch(main_belt_lineage(1), 5, 0);
        let kalman = KalmanConfig::default();
        let lineage = LineageFilterConfig::default();
        let params = NightAdvanceParams::default();
        let settings = VisitSettings {
            filter: FilterModel {
                kalman: &kalman,
                lineage: &lineage,
            },
            params: &params,
        };
        let observer = observer_at(NEXT);
        let center = root
            .filter
            .predict_to(&kalman, NEXT, &observer)
            .expect("the scenario propagates")
            .kf()
            .sky_position();
        let rows: Vec<_> = offsets
            .iter()
            .enumerate()
            .map(|(i, (dra, ddec))| {
                (
                    100 + i as ObsId,
                    center.ra + dra * ARCSEC,
                    center.dec + ddec * ARCSEC,
                    NEXT,
                    20.0,
                )
            })
            .collect();
        let visit = detections(&rows);
        let binner = HealpixBinner::new(10);
        let index = build_alert_bucket_index(visit.iter(), &binner);
        let next_id = AtomicU64::new(FIRST_ID);

        let association = associate(
            &root, &index, NEXT, &observer, settings, &binner, &next_id, 1,
        )
        .expect("the scenario propagates");
        (root, association, next_id.load(Ordering::Relaxed))
    }

    #[test]
    fn an_empty_visit_spawns_the_null_branch_only() {
        let (root, association, next_id) = associate_with(&[]);

        assert!(association.consumed.is_empty());
        assert_eq!(association.branches.len(), 1);
        let null = &association.branches[0];
        assert_eq!(null.branch_id, FIRST_ID);
        assert_eq!(null.track_ids(), root.track_ids());
        assert_eq!(next_id, FIRST_ID + 1);
    }

    #[test]
    fn a_close_detection_spawns_a_branch_and_a_far_one_none() {
        let (root, association, _) = associate_with(&[(0.2, -0.1), (0.0, 3600.0)]);

        assert_eq!(association.consumed, vec![100]);
        assert_eq!(association.branches.len(), 2);
        assert_eq!(association.branches[0].track_ids(), &[1, 100]);
        assert_eq!(association.branches[1].track_ids(), root.track_ids());
    }

    #[test]
    fn every_branch_has_a_fresh_id_and_the_null_branch_comes_last() {
        let (root, association, next_id) = associate_with(&[(0.3, 0.0), (-0.3, 0.2), (0.0, -0.4)]);

        assert_eq!(association.consumed.len(), 3);
        assert_eq!(association.branches.len(), 4);
        let ids: Vec<u64> = association.branches.iter().map(|b| b.branch_id).collect();
        assert_eq!(
            ids,
            vec![FIRST_ID, FIRST_ID + 1, FIRST_ID + 2, FIRST_ID + 3]
        );
        assert_eq!(next_id, FIRST_ID + 4);
        for branch in &association.branches {
            assert_eq!(branch.lineage_id, root.lineage_id);
            assert_eq!(branch.parent_branch_id, root.branch_id);
        }
        for (branch, obs) in association.branches.iter().zip(&association.consumed) {
            assert_eq!(branch.track_ids(), &[1, *obs]);
            assert_eq!(branch.n_real_updates, root.n_real_updates + 1);
        }
        let null = association.branches.last().expect("the null branch");
        assert_eq!(null.track_ids(), root.track_ids());
        assert_eq!(null.n_real_updates, root.n_real_updates);
    }
}
