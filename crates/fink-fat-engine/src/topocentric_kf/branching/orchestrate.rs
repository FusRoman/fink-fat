//! Per-visit orchestration building blocks: propagate, search, branch, score.
//!
//! Provides the per-lineage steps (coarse pre-filter, propagation, candidate
//! search, branching, LLR scoring) that
//! [`NightSession`](super::NightSession) drives visit by visit and wraps with
//! the per-night cap / N-scan / purge — steps 1–6 of
//! `kalman_update_instruction.md`'s per-night recap. Deliberately **not**
//! implemented here (see the `branching` module doc): inter-lineage
//! deduplication ("promotion"), orbital-fit arbitration, cross-run
//! persistence. Seeding brand-new lineages from observations no existing
//! lineage claims lives one level up, in
//! [`collection`](super::collection)/[`discovery`](super::discovery) — this
//! module only ever *advances* lineages that already exist.
//!
//! # Why this loops over visits, not the whole night at once
//!
//! A night is not one instant: at LSST cadence a single night holds
//! hundreds of distinct exposure epochs (~30s apart over ~8h). Propagating
//! every lineage to one shared per-night epoch and then updating against
//! candidates from many *different* actual epochs would compare a
//! predicted state against observations it was never propagated to — wrong,
//! not just imprecise. [`Visit`] groups observations that genuinely share
//! one epoch (see [`visit`](super::visit)); within one visit, "propagate
//! once, branch many candidates" ([`LineageFilter::predict_to`],
//! [`LineageFilter::branch_with`]) is exactly correct, since every
//! candidate in a visit really does share that epoch.
//!
//! [`LineageFilter::predict_to`]: crate::topocentric_kf::lineage_filter::LineageFilter::predict_to
//! [`LineageFilter::branch_with`]: crate::topocentric_kf::lineage_filter::LineageFilter::branch_with
//!
//! # Performance: avoid propagating every lineage at every visit
//!
//! Naively calling `predict_to` (a two-body Kepler solve) for *every*
//! lineage at *every* visit is
//! O(lineages × visits) — infeasible at LSST scale (potentially 10⁵–10⁶
//! lineages × ~10³ visits/night). This module gates that cost with a cheap
//! pre-filter: each branch is followed along a [`PrefilterPath`] predicted
//! twice per window ([`prefilter_path`]), checked against the visit's alert
//! index ([`lineage_might_be_in_visit`]) before paying for the real
//! propagation. See [`prefilter`](super::prefilter).

use std::sync::atomic::{AtomicU64, Ordering};

use nalgebra::{Matrix2, Vector2, Vector3};
use outfit::OutfitError;
use photom::{
    coordinates::equatorial::EquCoord,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};

use crate::{
    engine_config::{kalman_context::KalmanContext, night_advance_params::NightAdvanceParams},
    sky_index::{
        bucket::BucketIndex, clutter_density::local_clutter_density, healpix_binner::HealpixBinner,
    },
    topocentric_kf::{
        branching::{
            Branch,
            candidate_filters::apply_candidate_filters,
            candidate_search::find_candidates,
            detection_probability::detection_probability,
            llr_score::{null_branch_llr_delta, observation_llr_delta, photometric_llr_delta},
            prefilter::{PrefilterPath, SkyKnot, Window, might_be_in_visit},
            visit::Visit,
        },
        lineage_filter::LineageFilter,
        observer_state::get_observer,
        single_kalman::KFState,
    },
};

use crate::logging::LogTarget;

/// Structured log events for the per-night lineage orchestration
/// (propagate → search → branch → score → prune). See [`crate::logging`]
/// for the `.emit()` pattern.
pub enum OrchestrateEvent {
    VisitSummary {
        n_visits: usize,
    },
    /// Coarse per-night progress through the visit loop — gated modulo at
    /// the call site so a night with hundreds/thousands of visits never
    /// emits more than ~100 lines.
    VisitProgress {
        visit_index: usize,
        n_visits: usize,
    },
    ObserverResolutionFailed {
        epoch: f64,
    },
    LineagePropagationFailed {
        lineage_id: u64,
    },
    NightPruningSummary {
        n_branches_before_n_scan: usize,
        n_branches_after: usize,
    },
    /// The pre-filter's lineage index was built over a new window (see
    /// [`prefilter`](super::prefilter)).
    PrefilterIndexBuilt {
        window_start: f64,
        n_lineages: usize,
        /// Lineages a candidate at every visit (too fast or not finite to
        /// index).
        n_wide: usize,
    },
    /// What the pre-filter's lineage index saved over one night: the
    /// pre-filter ran `n_lineages_tested` times, instead of once per live
    /// lineage per visit (`n_lineage_visits`).
    PrefilterNightSummary {
        n_visits: usize,
        n_index_builds: usize,
        n_lineages_tested: usize,
        n_lineage_visits: usize,
    },
}

crate::impl_log_target!(
    OrchestrateEvent,
    "orchestrate",
    "Per-night orchestration of existing lineages: propagate, search, branch, score, prune",
    [tracing::Level::INFO, tracing::Level::DEBUG]
);

impl OrchestrateEvent {
    pub fn emit(&self) {
        use OrchestrateEvent::*;
        match self {
            VisitSummary { n_visits } => tracing::debug!(
                target: OrchestrateEvent::TARGET, n_visits, "Night split into visits"
            ),
            VisitProgress {
                visit_index,
                n_visits,
            } => tracing::info!(
                target: OrchestrateEvent::TARGET, visit_index, n_visits, "Processing visit"
            ),
            ObserverResolutionFailed { epoch } => tracing::debug!(
                target: OrchestrateEvent::TARGET, epoch, "Failed to resolve observer state for visit, skipping"
            ),
            LineagePropagationFailed { lineage_id } => tracing::debug!(
                target: OrchestrateEvent::TARGET, lineage_id,
                "Lineage filter failed to propagate for search-region construction, carrying lineage over unchanged this visit"
            ),
            NightPruningSummary {
                n_branches_before_n_scan,
                n_branches_after,
            } => tracing::debug!(
                target: OrchestrateEvent::TARGET, n_branches_before_n_scan, n_branches_after, "N-scan pruning summary"
            ),
            PrefilterIndexBuilt {
                window_start,
                n_lineages,
                n_wide,
            } => tracing::debug!(
                target: OrchestrateEvent::TARGET, window_start, n_lineages, n_wide, "Pre-filter lineage index built"
            ),
            PrefilterNightSummary {
                n_visits,
                n_index_builds,
                n_lineages_tested,
                n_lineage_visits,
            } => tracing::info!(
                target: OrchestrateEvent::TARGET, n_visits, n_index_builds, n_lineages_tested, n_lineage_visits,
                "Pre-filter summary"
            ),
        }
    }

    pub fn span() -> tracing::Span {
        tracing::info_span!(target: OrchestrateEvent::TARGET, "Advance branch collection")
    }
}

/// One existing lineage's cross-night gate outcome for a single visit —
/// passive diagnostics only (the engine's tracking logic ignores it). Lets an
/// evaluator measure gate *selectivity*: how many observations passed a
/// lineage's gate and, against ground truth, how many belonged to a different
/// object (contamination). `nights_since_seed` is `current_step −
/// last_real_update_step`, so `== 1` marks the first cross-night association
/// after seeding — the contamination hotspot.
#[derive(Debug, Clone)]
pub struct GateRecord {
    pub lineage_id: u64,
    pub nights_since_seed: usize,
    pub gated_obs_ids: Vec<ObsId>,
}

/// Resolve the observer's heliocentric state at `epoch`.
///
/// `representative_obs` is only used to identify *which* observer
/// (site/instrument) took this visit — any observation in the visit works,
/// they share one exposure.
pub fn resolve_observer_state(
    obs_dataset: &ObsDataset,
    kalman_context: &KalmanContext,
    representative_obs: &Observation,
    epoch: f64,
) -> Result<(Vector3<f64>, Vector3<f64>), OutfitError> {
    let observer = get_observer(obs_dataset, representative_obs)?;
    let helio_state = kalman_context
        .get_ephem()
        .helio_observer_state(observer, epoch)?;
    Ok((helio_state.helio_cart_pos, helio_state.helio_cart_vel))
}

/// A filter's knot at its own epoch, from its stored state: no propagation.
///
/// Exact for a branch spawned at the visit being processed, whose filter
/// sits at that visit's epoch.
pub fn stored_knot(filter: &LineageFilter, params: &NightAdvanceParams) -> SkyKnot {
    knot_of(filter.kf(), filter, params)
}

/// A filter's knot at `epoch`: the filter predicted there — two-body motion,
/// covariance included, the same prediction the gate makes — and the radius
/// of the search region it would search.
///
/// # Returns
/// `None` when the prediction fails.
pub fn predicted_knot(
    filter: &LineageFilter,
    epoch: f64,
    r_obs: Vector3<f64>,
    v_obs: Vector3<f64>,
    params: &NightAdvanceParams,
) -> Option<SkyKnot> {
    let predicted = filter.kf().predict(epoch, r_obs, v_obs).ok()?;
    Some(knot_of(&predicted, filter, params))
}

/// The knot of state `kf` of `filter`: its angular position and rates, and
/// the radius of its search region
/// ([`LineageFilter::search_region`](crate::topocentric_kf::lineage_filter::LineageFilter::search_region),
/// same covariance, χ² size and radius strategy).
fn knot_of(kf: &KFState, filter: &LineageFilter, params: &NightAdvanceParams) -> SkyKnot {
    let innovation = kf.sky_covariance() + Matrix2::from_diagonal(&Vector2::from(params.obs_noise));
    SkyKnot {
        epoch: kf.epoch,
        ra: kf.state[0],
        dec: kf.state[1],
        ra_dot: kf.state[2],
        dec_dot: kf.state[3],
        gate_radius: params
            .radius_strategy
            .radius(&innovation, filter.config().search_region_chi2),
    }
}

/// The path the pre-filter follows `branch` along over `window` (see
/// [`prefilter`](super::prefilter)): the Hermite curve between its knot at
/// the start of the window and its knot at the end.
///
/// The start knot is
/// * the branch's stored state when its filter is already inside the
///   window (spawned at one of its visits): no propagation;
/// * otherwise `start_knot` when it is at the window's start (the end knot
///   of the previous window, carried over), or a fresh prediction.
///
/// Falls back to a straight line through whichever knot exists, and to the
/// stored state when no prediction succeeds.
///
/// # Arguments
/// * `branch` – The branch to follow.
/// * `window` – The pre-filter's current window.
/// * `start_knot` – A knot already computed for this branch, reused when
///   it is at `window.start`.
/// * `observer_at_start`, `observer_at_end` – Observer heliocentric
///   position and velocity at the window's ends, `None` when unresolved.
/// * `params` – Search-region parameters (`obs_noise`, `radius_strategy`).
pub fn prefilter_path(
    branch: &Branch,
    window: Window,
    start_knot: Option<SkyKnot>,
    observer_at_start: Option<(Vector3<f64>, Vector3<f64>)>,
    observer_at_end: Option<(Vector3<f64>, Vector3<f64>)>,
    params: &NightAdvanceParams,
) -> PrefilterPath {
    let filter = &branch.filter;
    let from = if filter.kf().epoch >= window.start {
        Some(stored_knot(filter, params))
    } else {
        start_knot
            .filter(|knot| knot.epoch == window.start)
            .or_else(|| {
                let (r_obs, v_obs) = observer_at_start?;
                predicted_knot(filter, window.start, r_obs, v_obs, params)
            })
    };
    let to = observer_at_end
        .and_then(|(r_obs, v_obs)| predicted_knot(filter, window.end, r_obs, v_obs, params));
    match (from, to) {
        (Some(from), Some(to)) => PrefilterPath::between(from, to),
        (Some(knot), None) | (None, Some(knot)) => PrefilterPath::linear(knot),
        (None, None) => PrefilterPath::linear(stored_knot(filter, params)),
    }
}

/// Cheap rejection test: does `lineage`, followed along `path`, land near
/// any alert in `visit`?
///
/// The test of [`might_be_in_visit`] with the visit's alert index: see there
/// for what it does and why its radius is quantized to whole cells. `false`
/// means "definitely nothing nearby, skip the real propagation this visit".
///
/// # Arguments
/// * `path` – The lineage's path over the current window (see
///   [`prefilter_path`]).
/// * `visit`, `visit_bucket_index` – The visit and its alert index.
/// * `params` – Reads `quick_reject_radius_rad`.
/// * `spatial_binner` – Binner of the alert index.
pub fn lineage_might_be_in_visit(
    path: &PrefilterPath,
    visit: &Visit,
    visit_bucket_index: &BucketIndex<&Observation>,
    params: &NightAdvanceParams,
    spatial_binner: &HealpixBinner,
) -> bool {
    might_be_in_visit(
        path,
        visit.epoch,
        params.quick_reject_radius_rad,
        spatial_binner,
        |cell| visit_bucket_index.buckets.contains_key(&cell),
    )
}

/// Propagate one lineage's filter once (to this visit's epoch), search its
/// candidates, and spawn one observation branch per match plus the
/// mandatory null branch.
///
/// # Returns
/// The branches spawned for this lineage, plus the ids of every candidate
/// observation consumed (the caller merges these into the night's
/// `consumed_observation_ids`). `None` if the filter fails to propagate
/// this visit, or its search region is degenerate (logged at `trace`) — the
/// caller carries the lineage over unchanged instead, the same as when no
/// candidate is nearby.
#[allow(clippy::too_many_arguments)]
pub fn spawn_branches_for_lineage<'state_lf, 'filter_config>(
    lineage: &Branch<'state_lf, 'filter_config>,
    visit_bucket_index: &BucketIndex<&Observation>,
    epoch: f64,
    r_obs: Vector3<f64>,
    v_obs: Vector3<f64>,
    params: &NightAdvanceParams,
    spatial_binner: &HealpixBinner,
    next_branch_id: &AtomicU64,
    current_step: usize,
) -> Option<(Vec<Branch<'state_lf, 'filter_config>>, Vec<ObsId>)> {
    let Some((predicted_filter, search_region)) = lineage
        .filter
        .predict_to(epoch, r_obs, v_obs)
        .ok()
        .and_then(|predicted| {
            let region =
                predicted.search_region(params.obs_noise.into(), params.radius_strategy)?;
            Some((predicted, region))
        })
    else {
        OrchestrateEvent::LineagePropagationFailed {
            lineage_id: lineage.lineage_id,
        }
        .emit();
        return None;
    };

    let candidates = find_candidates(
        &search_region,
        lineage.track_ids().to_vec(),
        visit_bucket_index,
        spatial_binner,
        predicted_filter.config().gate_chi2,
        params.likelihood_threshold,
    );

    let predicted_magnitude = predicted_filter.predicted_apparent_magnitude();

    // Single per-visit clutter estimate at the region center, used only to
    // rank candidates in the top-K stage below — cheaper than, and
    // deliberately distinct from, the per-candidate density computed inside
    // the loop for each surviving candidate's own branch LLR.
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
    let filtered_matches = apply_candidate_filters(
        &search_region,
        &predicted_filter,
        predicted_magnitude,
        region_clutter_density,
        candidates.matches,
        params,
    );

    let mut branches = Vec::with_capacity(filtered_matches.len() + 1);
    let mut consumed_observation_ids = Vec::with_capacity(filtered_matches.len());
    for candidate in &filtered_matches {
        consumed_observation_ids.push(*candidate.observation.id());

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

        if let Ok(branch) = Branch::from_observation(
            &predicted_filter,
            lineage,
            candidate.observation,
            llr_delta,
            next_branch_id.fetch_add(1, Ordering::Relaxed),
            current_step,
        ) {
            branches.push(branch);
        }
    }

    let p_detection = null_branch_detection_probability(
        predicted_magnitude,
        params.limiting_magnitude,
        params.completeness_width_mag,
    );
    branches.push(Branch::from_null(
        &predicted_filter,
        lineage,
        null_branch_llr_delta(p_detection),
        next_branch_id.fetch_add(1, Ordering::Relaxed),
    ));

    Some((branches, consumed_observation_ids))
}

/// Detection probability for the null branch, from the filter's predicted
/// apparent magnitude (see
/// [`LineageFilter::predicted_apparent_magnitude`](crate::topocentric_kf::lineage_filter::LineageFilter::predicted_apparent_magnitude)).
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
