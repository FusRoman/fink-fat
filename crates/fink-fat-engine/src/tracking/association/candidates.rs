//! Match a visit's observations against a lineage's predicted filter.
//!
//! # Strategy
//! 1. Build a spatial index over the visit's observations once
//!    ([`build_alert_bucket_index`](crate::sky_index::bucket::build_alert_bucket_index)
//!    + [`HealpixBinner`]) — O(N log N).
//! 2. Cone-query it around the lineage's [`SearchRegion`] (radius
//!    [`SearchRegion::radius_rad`]): the region only bounds *where* to look.
//! 3. For each detection in the cone, compute its own
//!    [`Innovation`] against the predicted filter — `S` built with that
//!    detection's astrometric error and the model noise — and keep it when
//!    `d² ≤ gate_chi2` and its density `N(z; μ, S)` reaches the likelihood
//!    threshold. That innovation is the only one: the branch scoring, the
//!    cascade and the measurement update all reuse it.

use photom::{coordinates::equatorial::EquCoord, observation_dataset::observation::Observation};

use crate::{
    kalman::{Innovation, KalmanConfig, KalmanFilter},
    sky_index::{
        bucket::BucketIndex, healpix_binner::HealpixBinner, spatial_binner::SpatialBinner,
    },
    tracking::association::region::SearchRegion,
};

use crate::logging::LogTarget;

/// Structured log events for matching next-night observations against a
/// lineage's predicted search ellipse. See [`crate::logging`] for the
/// `.emit()` pattern. Deliberately `trace`-only: called once per lineage per
/// visit, i.e. potentially thousands of times a night.
pub enum CandidateSearchEvent {
    LineageSearchResult {
        n_region_candidates: usize,
        n_matches: usize,
    },
}

crate::impl_log_target!(
    CandidateSearchEvent,
    "candidate_search",
    "Matching next-night observations against a lineage's predicted search ellipse",
    [tracing::Level::TRACE]
);

impl CandidateSearchEvent {
    pub fn emit(&self) {
        match self {
            CandidateSearchEvent::LineageSearchResult {
                n_region_candidates,
                n_matches,
            } => tracing::trace!(
                target: CandidateSearchEvent::TARGET, n_region_candidates, n_matches, "Lineage candidate search result"
            ),
        }
    }
}

/// A visit observation that passed the lineage's χ² gate, with its
/// innovation against the predicted filter.
#[derive(Debug, Clone, Copy)]
pub struct CandidateMatch<'obs> {
    pub observation: &'obs Observation,
    /// The detection's innovation (`ν`, `S`, `d²`): reused by the update.
    pub innovation: Innovation,
    /// Its predictive likelihood `N(z; μ, S)` ([`Innovation::density`]).
    pub likelihood: f64,
}

/// Cone-query the spatial index around `region`'s center and radius.
///
/// This is a coarse over-approximation (whole HEALPix cells, not an exact
/// disk): candidates still need the χ² gate applied by
/// [`filter_candidates`].
fn query_region_candidates<'obs>(
    bucket_index: &BucketIndex<&'obs Observation>,
    spatial_binner: &HealpixBinner,
    region: &SearchRegion,
) -> Vec<&'obs Observation> {
    let center = EquCoord::new(region.center_ra(), 0.0, region.center_dec(), 0.0);
    let center_key = spatial_binner.key_for(&center);

    let mut neighbor_keys = spatial_binner.neighbors(center_key, region.radius_rad);
    neighbor_keys.sort_unstable();
    neighbor_keys.dedup();

    neighbor_keys
        .into_iter()
        .filter_map(|space_key| bucket_index.buckets.get(&space_key))
        .flat_map(|bucket| bucket.members.iter().copied())
        .collect()
}

/// Keep the detections whose own innovation against `predicted` passes the
/// gate `d² ≤ gate_chi2`, with a density of at least `likelihood_threshold`.
fn filter_candidates<'obs>(
    predicted: &KalmanFilter,
    kalman: &KalmanConfig,
    candidates: impl IntoIterator<Item = &'obs Observation>,
    gate_chi2: f64,
    likelihood_threshold: f64,
) -> Vec<CandidateMatch<'obs>> {
    candidates
        .into_iter()
        .filter_map(|observation| {
            let innovation = predicted.innovation(kalman, observation.equ_coord())?;
            let d2 = innovation.d2();
            if !d2.is_finite() || d2 > gate_chi2 {
                return None;
            }
            let likelihood = innovation.density();
            (likelihood >= likelihood_threshold).then_some(CandidateMatch {
                observation,
                innovation,
                likelihood,
            })
        })
        .collect()
}

/// Find the observations of the current visit that pass one lineage's gate.
///
/// # Arguments
/// * `search_region` – The lineage's predicted region, from
///   [`PredictedFilter::search_region`](crate::tracking::lineage_filter::PredictedFilter::search_region):
///   the cone the detections are looked for in.
/// * `predicted`, `kalman` – The lineage's filter predicted to the visit,
///   and the Kalman tuning (its model noise enters `S`).
/// * `bucket_index` – Spatial index of the current visit's observations
///   (built once per visit, shared across every lineage).
/// * `spatial_binner` – Same binner used to build `bucket_index`.
/// * `gate_chi2`, `likelihood_threshold` – The χ² gate on each detection's
///   own innovation, then the threshold on its density.
///
/// # Returns
/// The matches, in the order of the index's cells — possibly none, which is the common case at LSST cadence and simply means the following
/// branching step will spawn only the null branch.
#[allow(clippy::too_many_arguments)]
pub fn find_candidates<'obs>(
    search_region: &SearchRegion,
    predicted: &KalmanFilter,
    kalman: &KalmanConfig,
    bucket_index: &BucketIndex<&'obs Observation>,
    spatial_binner: &HealpixBinner,
    gate_chi2: f64,
    likelihood_threshold: f64,
) -> Vec<CandidateMatch<'obs>> {
    let candidates = query_region_candidates(bucket_index, spatial_binner, search_region);
    let n_region_candidates = candidates.len();
    let matches = filter_candidates(
        predicted,
        kalman,
        candidates,
        gate_chi2,
        likelihood_threshold,
    );

    CandidateSearchEvent::LineageSearchResult {
        n_region_candidates,
        n_matches: matches.len(),
    }
    .emit();

    matches
}

#[cfg(test)]
mod candidate_search_tests {
    use super::*;
    use nalgebra::Matrix2;
    use photom::{
        observation_dataset::{ObsDataset, observation::ObservationInput},
        photometry::{Filter, Photometry},
    };

    use crate::{
        kalman::SkyGaussian, seeding::sky::ARCSEC, sky_index::bucket::build_alert_bucket_index,
        tracking::association::region::RadiusStrategy,
    };

    fn mk_observation(id: u64, ra: f64, dec: f64, mjd_tt: f64) -> Observation {
        let obs_dataset = ObsDataset::empty();
        let pos_err = 0.5 * ARCSEC;
        let equ = EquCoord::new(ra, pos_err, dec, pos_err);
        let photometry = Photometry {
            magnitude: 20.0,
            error: 0.1,
            filter: Filter::String("r".to_string()),
        };
        let input = ObservationInput::new(id, equ, photometry, mjd_tt, None);
        let (obs_dataset, obs_id) = obs_dataset.push_observation(vec![input]).unwrap();
        obs_dataset
            .get_obs_by_index(*obs_id.first().unwrap())
            .unwrap()
            .clone()
    }

    /// A region around an isotropic Gaussian of `sigma_rad` standard
    /// deviation centered at `(center_ra, center_dec)`, with a cone of χ²
    /// size `region_chi2`, the shape `LineageFilter::search_region` produces.
    fn mk_region(
        center_ra: f64,
        center_dec: f64,
        sigma_rad: f64,
        region_chi2: f64,
    ) -> SearchRegion {
        let s = Matrix2::identity() * (sigma_rad * sigma_rad);
        let prediction = SkyGaussian::new(center_ra, center_dec, s)
            .expect("s is positive-definite by construction");
        SearchRegion::new(prediction, region_chi2, RadiusStrategy::Covariance)
    }

    #[test]
    fn query_region_candidates_only_returns_neighbor_cells() {
        let spatial_binner = HealpixBinner::new(10);

        let center_ra = 1.0;
        let center_dec = 0.2;
        let radius = 20.0 * ARCSEC;

        let near = mk_observation(0, center_ra + 2.0 * ARCSEC, center_dec, 60000.0);
        // Far enough that it cannot land in a HEALPix cell reachable from the
        // 20" cone query.
        let far = mk_observation(1, center_ra + 1.0, center_dec, 60000.0);

        let obs = [near, far];
        let obs_refs: Vec<&Observation> = obs.iter().collect();

        let bucket_index = build_alert_bucket_index(obs_refs.iter().copied(), &spatial_binner);

        // Radius `radius`: the cone of χ² 1 around a Gaussian of σ `radius`.
        let region = mk_region(center_ra, center_dec, radius, 1.0);

        let candidates = query_region_candidates(&bucket_index, &spatial_binner, &region);
        assert_eq!(candidates.len(), 1);
        assert_eq!(*candidates[0].id(), 0);
    }

    /// A filter at `(ra, dec)` with a sky uncertainty of `sigma` rad on
    /// each axis (the rest of the state irrelevant to the gate).
    fn mk_filter(ra: f64, dec: f64, sigma: f64) -> KalmanFilter {
        let state = nalgebra::Vector6::new(ra, dec, 0.0, 0.0, 2.0, 0.0);
        let covariance = nalgebra::Matrix6::from_diagonal(&nalgebra::Vector6::new(
            sigma * sigma,
            sigma * sigma,
            1e-12,
            1e-12,
            1e-4,
            1e-8,
        ));
        let observer = crate::kalman::Observer::new(nalgebra::Vector3::x(), nalgebra::Vector3::y());
        KalmanFilter::new(state, covariance, 60000.0, observer)
    }

    /// No model noise: `S` is the filter's sky covariance plus the
    /// detection's own 0.5″.
    fn exact() -> KalmanConfig {
        KalmanConfig {
            model_noise: 0.0,
            ..KalmanConfig::default()
        }
    }

    #[test]
    fn filter_candidates_applies_gate_then_likelihood_threshold() {
        let center_ra = 1.0;
        let center_dec = 0.2;
        let sigma = 5.0 * ARCSEC;
        let gate_chi2 = 23.0;
        let predicted = mk_filter(center_ra, center_dec, sigma);
        let kalman = exact();

        // At the center: passes the gate and has the highest likelihood.
        let center_obs = mk_observation(0, center_ra, center_dec, 60000.0);
        // ~3 sigma away: still inside the gate, but with lower likelihood.
        let near_obs = mk_observation(1, center_ra + 3.0 * sigma, center_dec, 60000.0);
        // Far outside the gate entirely.
        let far_obs = mk_observation(2, center_ra + 1.0, center_dec, 60000.0);
        let candidates = [&center_obs, &near_obs, &far_obs];

        // Threshold above the near-center likelihood: only the exact center
        // point survives.
        let halfway = mk_observation(3, center_ra + 1.5 * sigma, center_dec, 60000.0);
        let strict_threshold = predicted
            .innovation(&kalman, halfway.equ_coord())
            .expect("invertible")
            .density();
        let strict_matches = filter_candidates(
            &predicted,
            &kalman,
            candidates.iter().copied(),
            gate_chi2,
            strict_threshold,
        );
        let strict_ids: Vec<u64> = strict_matches.iter().map(|m| *m.observation.id()).collect();
        assert_eq!(strict_ids, vec![0]);

        // Threshold at zero: everything that passes the gate is kept, i.e.
        // the far-outside-the-gate point is still rejected regardless.
        let lenient_matches = filter_candidates(
            &predicted,
            &kalman,
            candidates.iter().copied(),
            gate_chi2,
            0.0,
        );
        let lenient_ids: Vec<u64> = lenient_matches
            .iter()
            .map(|m| *m.observation.id())
            .collect();
        assert_eq!(lenient_ids, vec![0, 1]);
        // Each match carries its own innovation, and its density.
        for m in &lenient_matches {
            let own = predicted
                .innovation(&kalman, m.observation.equ_coord())
                .expect("invertible");
            assert_eq!(m.innovation, own);
            assert_eq!(m.likelihood, own.density());
        }
    }

    #[test]
    fn the_model_noise_widens_the_gate() {
        let (ra, dec) = (1.0, 0.2);
        let predicted = mk_filter(ra, dec, 0.1 * ARCSEC);
        // 5″ away: far outside a sub-arcsecond `S`, inside one with 2″ of
        // model noise (d² ≈ 6).
        let obs = mk_observation(0, ra + 5.0 * ARCSEC / dec.cos(), dec, 60000.0);
        let with_model = KalmanConfig {
            model_noise: 2.0 * ARCSEC,
            ..KalmanConfig::default()
        };
        assert!(filter_candidates(&predicted, &exact(), [&obs], 23.0, 0.0).is_empty());
        assert_eq!(
            filter_candidates(&predicted, &with_model, [&obs], 23.0, 0.0).len(),
            1
        );
    }

    #[test]
    fn find_candidates_returns_the_gated_matches() {
        let center_ra = 1.0;
        let center_dec = 0.2;
        let sigma = 5.0 * ARCSEC;
        let gate_chi2 = 23.0;

        let region = mk_region(center_ra, center_dec, sigma, gate_chi2);
        let predicted = mk_filter(center_ra, center_dec, sigma);
        let center_obs = mk_observation(0, center_ra, center_dec, 60000.0);
        let obs = [center_obs];
        let obs_refs: Vec<&Observation> = obs.iter().collect();

        let spatial_binner = HealpixBinner::new(10);
        let bucket_index = build_alert_bucket_index(obs_refs.iter().copied(), &spatial_binner);

        let result = find_candidates(
            &region,
            &predicted,
            &exact(),
            &bucket_index,
            &spatial_binner,
            gate_chi2,
            0.0,
        );

        assert_eq!(result.len(), 1);
        assert_eq!(*result[0].observation.id(), 0);
    }
}
