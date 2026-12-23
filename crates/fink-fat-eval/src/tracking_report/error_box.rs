//! Kalman "error box" sizing of a lineage filter: its predictive search
//! region at the next night (the exact computation the engine gates
//! candidates with, [`PredictedFilter::search_region`](fink_fat_engine::tracking::PredictedFilter::search_region)) and its current 1σ
//! sky-plane uncertainty.

use photom::observation_dataset::{ObsDataset, observation::Observation};

use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    kalman::{Observer, sky::largest_eigenvalue_2x2},
    sky_index::{
        bucket::{BucketIndex, build_alert_bucket_index},
        healpix_binner::HealpixBinner,
    },
    tracking::{LineageFilter, SiteEphemeris, association::candidates::find_candidates},
};

/// Resolved observer state and spatial index for the *next* night, built
/// once per night and shared across every filter's predictive error-box
/// computation.
pub struct NextNightContext<'obs> {
    bucket_index: BucketIndex<&'obs Observation>,
    epoch: f64,
    observer: Observer,
}

/// Build the next-night context, or `None` if there is no next night, it has
/// no observations, or the observer state fails to resolve at its epoch
/// (treated as "no predictive metrics this night" rather than aborting the
/// run).
pub fn build_next_night_context<'obs>(
    obs_dataset: &ObsDataset,
    kalman_context: &KalmanContext,
    next_night_obs: &[&'obs Observation],
    spatial_binner: &HealpixBinner,
) -> Option<NextNightContext<'obs>> {
    let representative_obs = *next_night_obs.first()?;
    let epoch = representative_obs.mjd_tt();

    let observer = SiteEphemeris::new(obs_dataset, kalman_context)
        .try_observer(representative_obs, epoch)
        .ok()?;

    let bucket_index = build_alert_bucket_index(next_night_obs.iter().copied(), spatial_binner);

    Some(NextNightContext {
        bucket_index,
        epoch,
        observer,
    })
}

/// One filter's predicted error box for the next night: bounding radius and
/// how many of the next night's observations actually fall inside it.
pub struct PredictedErrorBox {
    pub radius_arcsec: f64,
    pub n_observations_in_box: usize,
}

/// Predict `filter`'s search region at `next_night`'s epoch (exactly the
/// computation the engine runs for real candidate gating) and count how
/// many of the next night's observations land inside it.
///
/// # Returns
///
/// `None` if the filter fails to propagate (e.g. singular Jacobian) or the
/// radius is not finite — dropped from the night's aggregate rather than
/// treated as an error.
pub fn predictive_error_box(
    filter: &LineageFilter,
    next_night: &NextNightContext,
    spatial_binner: &HealpixBinner,
    kalman_context: &KalmanContext,
    engine_config: &EngineConfig,
) -> Option<PredictedErrorBox> {
    let advance_params = &engine_config.advance_params;

    let predicted = filter
        .predict_to(
            &kalman_context.config,
            next_night.epoch,
            &next_night.observer,
        )
        .ok()?;
    let region = predicted.search_region(
        &kalman_context.config,
        &engine_config.lineage_filter,
        advance_params.obs_noise.into(),
        advance_params.radius_strategy,
    )?;

    let radius_arcsec = region.radius_rad.to_degrees() * 3600.0;
    if !radius_arcsec.is_finite() {
        return None;
    }

    let candidates = find_candidates(
        &region,
        predicted.kf(),
        &kalman_context.config,
        &next_night.bucket_index,
        spatial_binner,
        engine_config.lineage_filter.gate_chi2,
        advance_params.likelihood_threshold,
    );

    Some(PredictedErrorBox {
        radius_arcsec,
        n_observations_in_box: candidates.len(),
    })
}

/// Same ceiling as the engine's own `RadiusStrategy::Clamped` safety net
/// (`NightAdvanceParams`'s default, 30 arcmin) — a radius beyond this is not
/// a real physical uncertainty, it's the numerically ill-conditioned
/// covariance a long-surviving lineage's drifting range estimate can produce
/// (see `propagate_covariance`'s doc in
/// `fink_fat_engine::kalman::predict`). Filtered
/// out entirely rather than clamped to this value: a 1e14 arcsec reading is
/// not "30 arcmin degraded", it's an invalid measurement that would still
/// corrupt mean/median if merely clamped.
pub const MAX_ERROR_BOX_RADIUS_ARCSEC: f64 = 1800.0;

/// The filter's current 1σ sky-plane bounding radius (arcsec): the square
/// root of the largest eigenvalue of its sky covariance.
///
/// # Returns
///
/// `None` when the sky covariance is not finite, or the radius exceeds [`MAX_ERROR_BOX_RADIUS_ARCSEC`]
/// (numerically ill-conditioned, not a real uncertainty).
pub fn error_box_radius_arcsec(filter: &LineageFilter) -> Option<f64> {
    let covariance = filter.kf().sky_covariance();
    if !covariance.iter().all(|x| x.is_finite()) {
        return None;
    }
    let radius = largest_eigenvalue_2x2(&covariance)
        .max(0.0)
        .sqrt()
        .to_degrees()
        * 3600.0;
    (radius <= MAX_ERROR_BOX_RADIUS_ARCSEC).then_some(radius)
}
