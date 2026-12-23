//! Post-gate candidate-filter cascade, applied to the candidates found in a
//! lineage's predicted search region *before* any branch is spawned.
//!
//! The gate of [`candidate_search`](super::candidates)
//! (Mahalanobis + predictive-likelihood threshold) is purely
//! astrometric and deliberately generous — see `NightAdvanceParams`'
//! `gate_chi2`/`likelihood_threshold` docs. In real ZTF-cadence fields that
//! leaves genuine contamination: multiple unrelated alerts inside one
//! lineage's error box, each of which would otherwise spawn its own branch.
//!
//! Every stage below was validated offline (`fink-fat-eval`'s
//! `candidate_filters` shadow study, full-dataset run) to remove a large
//! fraction of that contamination for a negligible true-observation loss —
//! see each [`NightAdvanceParams`] field's doc for the measured numbers.
//! Each stage is a no-op when its config field is `0.0`/`0` ("disabled" —
//! the same sentinel convention `NightAdvanceParams` already uses
//! elsewhere), so this module changes nothing for any deployment that
//! hasn't opted in.

use nalgebra::Vector2;
use outfit::constants::RAD2ARC;

use crate::{
    engine_config::night_advance_params::NightAdvanceParams,
    kalman::{KalmanFilter, sky::wrap_angle},
    tracking::association::{
        candidates::CandidateMatch,
        region::SearchRegion,
        score::{observation_llr_delta, photometric_llr_delta},
    },
};

/// Run every enabled stage of the candidate-filter cascade, in order:
/// photometric → cross-track → relative-likelihood → top-K rank-and-cap.
///
/// # Arguments
/// * `region` – The lineage's predicted search region this visit (for the
///   cross-track gate's center/covariances).
/// * `predicted` – The lineage's Kalman filter already predicted to this
///   visit's epoch (for the cross-track gate's motion direction).
/// * `predicted_magnitude` – The filter's predicted apparent magnitude, or
///   `None` with no photometric history yet — see
///   [`PredictedFilter::predicted_apparent_magnitude`](crate::tracking::lineage_filter::PredictedFilter::predicted_apparent_magnitude).
/// * `clutter_density` – Local alert density at the region's center (alerts
///   per steradian), used only by the top-K stage's ranking score — see
///   [`crate::sky_index::clutter_density::local_clutter_density`].
///   Deliberately a single per-visit estimate at the region center rather
///   than a per-candidate one, matching what was validated offline.
/// * `candidates` – Candidates that already passed the astrometric gate.
/// * `params` – Cascade thresholds, plus `photometric_sigma_mag` (shared
///   with the downstream branch LLR scoring) for the top-K stage's score.
pub fn apply_candidate_filters<'obs>(
    region: &SearchRegion,
    predicted: &KalmanFilter,
    predicted_magnitude: Option<f64>,
    clutter_density: f64,
    mut candidates: Vec<CandidateMatch<'obs>>,
    params: &NightAdvanceParams,
) -> Vec<CandidateMatch<'obs>> {
    if params.candidate_photometric_max_delta_mag > 0.0
        && let Some(predicted_magnitude) = predicted_magnitude
    {
        let max_delta = params.candidate_photometric_max_delta_mag;
        candidates.retain(|c| {
            (c.observation.photometry().magnitude - predicted_magnitude).abs() <= max_delta
        });
    }

    if params.candidate_cross_track_k_sigma > 0.0
        && let Some((ux, uy, sigma_cross)) = cross_track_direction_and_sigma(region, predicted)
    {
        let limit = (params.candidate_cross_track_k_sigma * sigma_cross)
            .max(params.candidate_cross_track_floor_arcsec);
        let (center_ra, center_dec) = (region.center_ra(), region.center_dec());
        let cos_dec = center_dec.cos();
        candidates.retain(|c| {
            let coord = c.observation.equ_coord();
            let dx = wrap_angle(coord.ra - center_ra) * cos_dec * RAD2ARC;
            let dy = (coord.dec - center_dec) * RAD2ARC;
            let cross = -dx * uy + dy * ux;
            cross.abs() <= limit
        });
    }

    if params.candidate_rel_likelihood_alpha > 0.0 {
        // `f64::max` ignores NaN, so `l_max` is 0.0 (not NaN) on an empty or
        // degenerate likelihood set — the guard below then keeps everything.
        let l_max = candidates.iter().map(|c| c.likelihood).fold(0.0, f64::max);
        if l_max > 0.0 {
            let threshold = params.candidate_rel_likelihood_alpha * l_max;
            candidates.retain(|c| c.likelihood >= threshold);
        }
    }

    if params.max_candidates_per_visit > 0 && candidates.len() > params.max_candidates_per_visit {
        candidates.sort_by(|a, b| {
            let score_of = |c: &CandidateMatch<'obs>| {
                observation_llr_delta(c.likelihood, clutter_density)
                    + photometric_llr_delta(
                        predicted_magnitude,
                        c.observation.photometry().magnitude,
                        params.photometric_sigma_mag,
                    )
            };
            score_of(b).total_cmp(&score_of(a))
        });
        candidates.truncate(params.max_candidates_per_visit);
    }

    candidates
}

/// Tangent-plane unit direction of the filter's predicted apparent motion
/// `(ux, uy)`, plus the search region's 1-sigma cross-track extent (arcsec)
/// — the shared inputs of the cross-track gate.
///
/// `None` when the motion direction is degenerate (zero norm), or the
/// cross-track variance is not strictly positive.
fn cross_track_direction_and_sigma(
    region: &SearchRegion,
    predicted: &KalmanFilter,
) -> Option<(f64, f64, f64)> {
    let state = predicted.state();
    let (ra_dot, dec_dot, mean_dec) = (state[2], state[3], state[1]);
    let vx = ra_dot * mean_dec.cos();
    let vy = dec_dot;
    let speed = (vx * vx + vy * vy).sqrt();
    if !speed.is_finite() || speed <= 0.0 {
        return None;
    }
    let (ux, uy) = (vx / speed, vy / speed);

    // Cross-track projection of a tangent-plane displacement is
    // `-dx·uy + dy·ux` with `dx = ΔRA·cosδ, dy = ΔDec`; applied to a *raw*
    // (ΔRA, ΔDec) covariance that is the row vector `a = (-uy·cosδ, ux)`.
    let a = Vector2::new(-uy * region.center_dec().cos(), ux);
    let var = (a.transpose() * region.prediction.s * a)[(0, 0)];
    if !var.is_finite() || var <= 0.0 {
        return None;
    }
    Some((ux, uy, var.sqrt() * RAD2ARC))
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector2;
    use photom::observation_dataset::{ObsId, observation::Observation};
    use proptest::prelude::*;

    use super::*;
    use crate::{
        engine_config::lineage_filter_config::LineageFilterConfig,
        kalman::{
            KalmanConfig,
            test_support::{ARCSEC, T0, observer_at},
        },
        tracking::test_support::{detections, main_belt_filter},
    };

    const NEXT: f64 = T0 + 1.0;

    /// The scenario's filter predicted to `NEXT` and its search region.
    fn predicted_region() -> (KalmanFilter, SearchRegion) {
        let filter = crate::tracking::LineageFilter::new(main_belt_filter(), 0);
        let prediction = filter
            .predict_to(&KalmanConfig::default(), NEXT, &observer_at(NEXT))
            .expect("the scenario propagates");
        let params = NightAdvanceParams::default();
        let region = prediction
            .search_region(
                &KalmanConfig::default(),
                &LineageFilterConfig::default(),
                Vector2::from(params.obs_noise),
                params.radius_strategy,
            )
            .expect("S is positive definite");
        (prediction.kf().clone(), region)
    }

    /// One candidate: offsets from the region center (arcsec), magnitude,
    /// likelihood.
    type Row = (f64, f64, f64, f64);

    fn candidate_rows() -> impl Strategy<Value = Vec<Row>> {
        prop::collection::vec(
            (-30.0..30.0f64, -30.0..30.0f64, 17.0..23.0f64, 0.0..1e12f64),
            0..12,
        )
    }

    fn observations(region: &SearchRegion, rows: &[Row]) -> Vec<Observation> {
        let rows: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy, magnitude, _))| {
                (
                    i as ObsId + 1,
                    region.center_ra() + dx * ARCSEC,
                    region.center_dec() + dy * ARCSEC,
                    NEXT,
                    magnitude,
                )
            })
            .collect();
        detections(&rows)
    }

    /// The candidates, each with its own innovation under `predicted`; the
    /// likelihood is the row's, drawn independently to exercise the cascade.
    fn matches<'a>(
        predicted: &KalmanFilter,
        observations: &'a [Observation],
        rows: &[Row],
    ) -> Vec<CandidateMatch<'a>> {
        observations
            .iter()
            .zip(rows)
            .map(|(observation, row)| CandidateMatch {
                observation,
                innovation: predicted
                    .innovation(&KalmanConfig::default(), observation.equ_coord())
                    .expect("S is positive definite"),
                likelihood: row.3,
            })
            .collect()
    }

    fn ids(candidates: &[CandidateMatch<'_>]) -> Vec<ObsId> {
        candidates.iter().map(|c| *c.observation.id()).collect()
    }

    /// Cascade settings: every stage off but the ones set by `tune`.
    fn params_with(tune: impl FnOnce(&mut NightAdvanceParams)) -> NightAdvanceParams {
        let mut params = NightAdvanceParams {
            candidate_photometric_max_delta_mag: 0.0,
            candidate_cross_track_k_sigma: 0.0,
            candidate_rel_likelihood_alpha: 0.0,
            max_candidates_per_visit: 0,
            ..NightAdvanceParams::default()
        };
        tune(&mut params);
        params
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn a_disabled_cascade_keeps_everything_in_order(rows in candidate_rows()) {
            let (predicted, region) = predicted_region();
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);

            let output = apply_candidate_filters(
                &region, &predicted, Some(20.0), 1e6, input.clone(), &params_with(|_| {}),
            );

            prop_assert_eq!(ids(&output), ids(&input));
        }

        #[test]
        fn the_cascade_only_removes_and_caps(
            rows in candidate_rows(),
            max_delta in prop::option::of(0.1..3.0f64),
            k_sigma in prop::option::of(0.5..5.0f64),
            alpha in prop::option::of(1e-6..0.9f64),
            cap in prop::option::of(1usize..6),
            predicted_magnitude in prop::option::of(18.0..22.0f64),
        ) {
            let (predicted, region) = predicted_region();
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);
            let params = params_with(|p| {
                p.candidate_photometric_max_delta_mag = max_delta.unwrap_or(0.0);
                p.candidate_cross_track_k_sigma = k_sigma.unwrap_or(0.0);
                p.candidate_rel_likelihood_alpha = alpha.unwrap_or(0.0);
                p.max_candidates_per_visit = cap.unwrap_or(0);
            });

            let output = apply_candidate_filters(
                &region, &predicted, predicted_magnitude, 1e6, input.clone(), &params,
            );

            let input_ids = ids(&input);
            let output_ids = ids(&output);
            prop_assert!(output_ids.iter().all(|id| input_ids.contains(id)));
            let mut unique = output_ids.clone();
            unique.dedup();
            prop_assert_eq!(unique.len(), output_ids.len());
            if let Some(cap) = cap {
                prop_assert!(output.len() <= cap);
            }
            if input.is_empty() {
                prop_assert!(output.is_empty());
            }
        }

        #[test]
        fn the_photometric_stage_keeps_exactly_the_close_magnitudes(
            rows in candidate_rows(),
            max_delta in 0.1..3.0f64,
            predicted_magnitude in 18.0..22.0f64,
        ) {
            let (predicted, region) = predicted_region();
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);
            let params = params_with(|p| p.candidate_photometric_max_delta_mag = max_delta);

            let output = apply_candidate_filters(
                &region, &predicted, Some(predicted_magnitude), 1e6, input.clone(), &params,
            );

            let expected: Vec<ObsId> = input
                .iter()
                .filter(|c| (c.observation.photometry().magnitude - predicted_magnitude).abs() <= max_delta)
                .map(|c| *c.observation.id())
                .collect();
            prop_assert_eq!(ids(&output), expected);

            // Without a magnitude history, the stage is skipped.
            let without = apply_candidate_filters(
                &region, &predicted, None, 1e6, input.clone(), &params,
            );
            prop_assert_eq!(ids(&without), ids(&input));
        }

        #[test]
        fn the_relative_likelihood_stage_keeps_exactly_the_likely_ones(
            rows in candidate_rows(),
            alpha in 1e-6..1.0f64,
        ) {
            let (predicted, region) = predicted_region();
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);
            let params = params_with(|p| p.candidate_rel_likelihood_alpha = alpha);

            let output = apply_candidate_filters(
                &region, &predicted, None, 1e6, input.clone(), &params,
            );

            let l_max = input.iter().map(|c| c.likelihood).fold(0.0, f64::max);
            let expected: Vec<ObsId> = input
                .iter()
                .filter(|c| l_max <= 0.0 || c.likelihood >= alpha * l_max)
                .map(|c| *c.observation.id())
                .collect();
            prop_assert_eq!(ids(&output), expected);
        }

        #[test]
        fn the_top_k_stage_keeps_the_best_scores(
            rows in candidate_rows(),
            cap in 1usize..6,
            predicted_magnitude in prop::option::of(18.0..22.0f64),
        ) {
            let (predicted, region) = predicted_region();
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);
            let params = params_with(|p| p.max_candidates_per_visit = cap);
            let clutter_density = 1e6;

            let output = apply_candidate_filters(
                &region, &predicted, predicted_magnitude, clutter_density, input.clone(), &params,
            );

            prop_assert_eq!(output.len(), input.len().min(cap));
            if input.len() > cap {
                let score = |c: &CandidateMatch<'_>| {
                    observation_llr_delta(c.likelihood, clutter_density)
                        + photometric_llr_delta(
                            predicted_magnitude,
                            c.observation.photometry().magnitude,
                            params.photometric_sigma_mag,
                        )
                };
                let kept = ids(&output);
                prop_assert!(output.windows(2).all(|w| score(&w[0]) >= score(&w[1])));
                let worst_kept = output.iter().map(score).fold(f64::INFINITY, f64::min);
                for dropped in input.iter().filter(|c| !kept.contains(c.observation.id())) {
                    prop_assert!(score(dropped) <= worst_kept);
                }
            } else {
                prop_assert_eq!(ids(&output), ids(&input));
            }
        }

        #[test]
        fn the_cross_track_stage_keeps_the_along_track_line(
            along in -30.0..30.0f64,
            across in -30.0..30.0f64,
            k_sigma in 0.5..5.0f64,
        ) {
            let (predicted, region) = predicted_region();
            let state = predicted.state();
            let (vx, vy) = (state[2] * state[1].cos(), state[3]);
            let speed = (vx * vx + vy * vy).sqrt();
            let (ux, uy) = (vx / speed, vy / speed);
            // A detection `along` arcsec along the motion, `across` across it.
            let (dx, dy) = (along * ux - across * uy, along * uy + across * ux);
            let cos_dec = region.center_dec().cos();
            let rows = [(dx / cos_dec, dy, 20.0, 1.0)];
            let observations = observations(&region, &rows);
            let input = matches(&predicted, &observations, &rows);
            let params = params_with(|p| p.candidate_cross_track_k_sigma = k_sigma);

            let output = apply_candidate_filters(
                &region, &predicted, None, 1e6, input, &params,
            );

            let (_, _, sigma_cross) =
                cross_track_direction_and_sigma(&region, &predicted).expect("a moving object");
            let limit = (k_sigma * sigma_cross).max(params.candidate_cross_track_floor_arcsec);
            // Away from the boundary, where the RA wrap round-off cannot flip it.
            prop_assume!((across.abs() - limit).abs() > 1e-6);
            prop_assert_eq!(output.len() == 1, across.abs() <= limit);
        }
    }
}
