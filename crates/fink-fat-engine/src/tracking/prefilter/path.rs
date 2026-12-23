//! The pre-filter's path of a branch: its knots, predicted by its own
//! filter, and the test of that path against a visit.
//!
//! The bridge between the pure geometry of the pre-filter ([`track`],
//! [`decision`]) and the branches: everything here reads a branch's
//! [`KalmanFilter`].
//!
//! [`track`]: super::track
//! [`decision`]: super::decision

use nalgebra::{Matrix2, Vector2};
use photom::observation_dataset::observation::Observation;

use crate::{
    kalman::{KalmanFilter, Observer},
    sky_index::{bucket::BucketIndex, healpix_binner::HealpixBinner},
    tracking::{
        Branch,
        association::VisitSettings,
        lineage_filter::LineageFilter,
        prefilter::{PrefilterPath, SkyKnot, Window, might_be_in_visit},
        visit::Visit,
    },
};

/// A filter's knot at its own epoch, from its stored state: no propagation.
///
/// Exact for a branch spawned at the visit being processed, whose filter
/// sits at that visit's epoch.
pub fn stored_knot(filter: &LineageFilter, settings: VisitSettings<'_>) -> SkyKnot {
    knot_of(filter.kf(), settings)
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
    observer: &Observer,
    settings: VisitSettings<'_>,
) -> Option<SkyKnot> {
    let predicted = filter
        .kf()
        .predict(settings.filter.kalman, epoch, observer)
        .ok()?;
    Some(knot_of(&predicted, settings))
}

/// The knot of state `kf`: its angular position and rates, and the radius of
/// its search region
/// ([`PredictedFilter::search_region`](crate::tracking::lineage_filter::PredictedFilter::search_region):
/// same covariance, χ² size and radius strategy).
fn knot_of(kf: &KalmanFilter, settings: VisitSettings<'_>) -> SkyKnot {
    let params = settings.params;
    let innovation = kf.sky_covariance() + Matrix2::from_diagonal(&Vector2::from(params.obs_noise));
    let state = kf.state();
    SkyKnot {
        epoch: kf.epoch(),
        ra: state[0],
        dec: state[1],
        ra_dot: state[2],
        dec_dot: state[3],
        gate_radius: params
            .radius_strategy
            .radius(&innovation, settings.filter.lineage.search_region_chi2),
    }
}

/// The path the pre-filter follows `branch` along over `window` (see
/// [`prefilter`](super)): the Hermite curve between its knot at the start of
/// the window and its knot at the end.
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
/// * `observer_at_start`, `observer_at_end` – Observer heliocentric state at
///   the window's ends, `None` when unresolved.
/// * `settings` – Kalman tuning and search-region settings.
pub fn prefilter_path(
    branch: &Branch,
    window: Window,
    start_knot: Option<SkyKnot>,
    observer_at_start: Option<&Observer>,
    observer_at_end: Option<&Observer>,
    settings: VisitSettings<'_>,
) -> PrefilterPath {
    let filter = &branch.filter;
    let from = if filter.kf().epoch() >= window.start {
        Some(stored_knot(filter, settings))
    } else {
        start_knot
            .filter(|knot| knot.epoch == window.start)
            .or_else(|| predicted_knot(filter, window.start, observer_at_start?, settings))
    };
    let to =
        observer_at_end.and_then(|observer| predicted_knot(filter, window.end, observer, settings));
    match (from, to) {
        (Some(from), Some(to)) => PrefilterPath::between(from, to),
        (Some(knot), None) | (None, Some(knot)) => PrefilterPath::linear(knot),
        (None, None) => PrefilterPath::linear(stored_knot(filter, settings)),
    }
}

/// Cheap rejection test: does a lineage, followed along `path`, land near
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
/// * `quick_reject_radius_rad` – Floor of the test's radius.
/// * `spatial_binner` – Binner of the alert index.
pub fn lineage_might_be_in_visit(
    path: &PrefilterPath,
    visit: &Visit,
    visit_bucket_index: &BucketIndex<&Observation>,
    quick_reject_radius_rad: f64,
    spatial_binner: &HealpixBinner,
) -> bool {
    might_be_in_visit(
        path,
        visit.epoch,
        quick_reject_radius_rad,
        spatial_binner,
        |cell| visit_bucket_index.buckets.contains_key(&cell),
    )
}
