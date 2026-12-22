//! Match a visit's observations against a lineage's predicted search ellipse.
//!
//! Works on the [`LineageFilter`](crate::topocentric_kf::lineage_filter::LineageFilter)'s
//! [`SearchRegion`] with a two-stage gate: a cone query, then a
//! Mahalanobis/likelihood filter.
//!
//! # Strategy
//! 1. Build a spatial index over the next night's observations once
//!    ([`build_alert_bucket_index`](crate::sky_index::bucket::build_alert_bucket_index)
//!    + [`HealpixBinner`]) — O(N log N).
//! 2. For a lineage's predicted [`SearchRegion`], cone-query the spatial index
//!    around the predicted position with radius
//!    [`SearchRegion::radius_rad`], then for each candidate apply the
//!    Mahalanobis gate
//!    ([`SkyGaussian::contains`](crate::topocentric_kf::search_region::SkyGaussian::contains))
//!    before computing its predictive likelihood
//!    ([`SkyGaussian::density`](crate::topocentric_kf::search_region::SkyGaussian::density)).

use photom::{
    coordinates::equatorial::EquCoord,
    observation_dataset::{ObsId, observation::Observation},
};

use crate::{
    sky_index::{
        bucket::BucketIndex, healpix_binner::HealpixBinner, spatial_binner::SpatialBinner,
    },
    topocentric_kf::search_region::SearchRegion,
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

/// A visit observation accepted inside the lineage's predicted error
/// ellipse, with its predictive likelihood.
#[derive(Debug, Clone, Copy)]
pub struct CandidateMatch<'obs> {
    pub observation: &'obs Observation,
    pub likelihood: f64,
}

/// Candidate matches found for a single lineage.
#[derive(Debug, Clone)]
pub struct LineageCandidates<'obs> {
    /// Association history of the lineage these candidates were matched
    /// against, i.e. [`LineageFilter::track_ids`](crate::topocentric_kf::lineage_filter::LineageFilter::track_ids) —
    /// identifies the lineage without needing a fictional pair-id type.
    pub track_ids: Vec<ObsId>,
    /// Predicted search region the candidates were evaluated against.
    pub search_region: SearchRegion,
    pub matches: Vec<CandidateMatch<'obs>>,
}

/// Cone-query the spatial index around `region`'s center and radius.
///
/// This is a coarse over-approximation (whole HEALPix cells, not an exact
/// disk): candidates still need the Mahalanobis gate applied by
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

/// Apply the two-stage gate described in the module docs: the Mahalanobis
/// test, then the predictive likelihood of the survivors.
fn filter_candidates<'obs>(
    region: &SearchRegion,
    candidates: impl IntoIterator<Item = &'obs Observation>,
    gate_chi2: f64,
    likelihood_threshold: f64,
) -> Vec<CandidateMatch<'obs>> {
    candidates
        .into_iter()
        .filter_map(|observation| {
            let coord = observation.equ_coord();
            if !region.prediction.contains(coord.ra, coord.dec, gate_chi2) {
                return None;
            }
            let likelihood = region.prediction.density(coord.ra, coord.dec);
            (likelihood >= likelihood_threshold).then_some(CandidateMatch {
                observation,
                likelihood,
            })
        })
        .collect()
}

/// Find the observations of the current visit falling inside one lineage's
/// predicted search ellipse.
///
/// # Arguments
/// * `search_region` – The lineage's predicted region, from
///   [`LineageFilter::search_region`](crate::topocentric_kf::lineage_filter::LineageFilter::search_region).
/// * `track_ids` – Association history of the lineage, used to identify it
///   in the returned [`LineageCandidates`].
/// * `bucket_index` – Spatial index of the current visit's observations
///   (built once per visit, shared across every lineage).
/// * `spatial_binner` – Same binner used to build `bucket_index`.
/// * `gate_chi2`, `likelihood_threshold` – Two-stage gate parameters
///   (Mahalanobis gate, then predictive-likelihood threshold).
///
/// # Returns
/// The lineage's [`LineageCandidates`] — possibly with an empty `matches` list,
/// which is the common case at LSST cadence and simply means the following
/// branching step will spawn only the null branch.
pub fn find_candidates<'obs>(
    search_region: &SearchRegion,
    track_ids: Vec<ObsId>,
    bucket_index: &BucketIndex<&'obs Observation>,
    spatial_binner: &HealpixBinner,
    gate_chi2: f64,
    likelihood_threshold: f64,
) -> LineageCandidates<'obs> {
    let candidates = query_region_candidates(bucket_index, spatial_binner, search_region);
    let n_region_candidates = candidates.len();
    let matches = filter_candidates(search_region, candidates, gate_chi2, likelihood_threshold);

    CandidateSearchEvent::LineageSearchResult {
        n_region_candidates,
        n_matches: matches.len(),
    }
    .emit();

    LineageCandidates {
        track_ids,
        search_region: search_region.clone(),
        matches,
    }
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
        seeding::sky::ARCSEC,
        sky_index::bucket::build_alert_bucket_index,
        topocentric_kf::search_region::{RadiusStrategy, SkyGaussian},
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

    #[test]
    fn filter_candidates_applies_gate_then_likelihood_threshold() {
        let center_ra = 1.0;
        let center_dec = 0.2;
        let sigma = 5.0 * ARCSEC;
        let gate_chi2 = 23.0; // ~99.999% gate, matches LineageFilterConfig::default().gate_chi2

        let region = mk_region(center_ra, center_dec, sigma, gate_chi2);

        // At the center: passes the gate and has the highest likelihood.
        let center_obs = mk_observation(0, center_ra, center_dec, 60000.0);
        // ~3 sigma away: still inside the gate, but with lower likelihood.
        let near_obs = mk_observation(1, center_ra + 3.0 * sigma, center_dec, 60000.0);
        // Far outside the gate entirely.
        let far_obs = mk_observation(2, center_ra + 1.0, center_dec, 60000.0);

        let candidates = [&center_obs, &near_obs, &far_obs];

        // Threshold above the near-center likelihood: only the exact center
        // point survives.
        let strict_threshold = region
            .prediction
            .density(center_ra + 1.5 * sigma, center_dec);
        let strict_matches = filter_candidates(
            &region,
            candidates.iter().copied(),
            gate_chi2,
            strict_threshold,
        );
        let strict_ids: Vec<u64> = strict_matches.iter().map(|m| *m.observation.id()).collect();
        assert_eq!(strict_ids, vec![0]);

        // Threshold at zero: everything that passes the gate is kept, i.e.
        // the far-outside-the-gate point is still rejected regardless.
        let lenient_matches =
            filter_candidates(&region, candidates.iter().copied(), gate_chi2, 0.0);
        let mut lenient_ids: Vec<u64> = lenient_matches
            .iter()
            .map(|m| *m.observation.id())
            .collect();
        lenient_ids.sort_unstable();
        assert_eq!(lenient_ids, vec![0, 1]);
    }

    #[test]
    fn find_candidates_wires_track_ids_through_to_the_result() {
        let center_ra = 1.0;
        let center_dec = 0.2;
        let sigma = 5.0 * ARCSEC;
        let gate_chi2 = 23.0;

        let region = mk_region(center_ra, center_dec, sigma, gate_chi2);
        let center_obs = mk_observation(0, center_ra, center_dec, 60000.0);
        let obs = [center_obs];
        let obs_refs: Vec<&Observation> = obs.iter().collect();

        let spatial_binner = HealpixBinner::new(10);
        let bucket_index = build_alert_bucket_index(obs_refs.iter().copied(), &spatial_binner);

        let track_ids = vec![10u64, 11u64];
        let result = find_candidates(
            &region,
            track_ids.clone(),
            &bucket_index,
            &spatial_binner,
            gate_chi2,
            0.0,
        );

        assert_eq!(result.track_ids, track_ids);
        assert_eq!(result.matches.len(), 1);
    }
}
