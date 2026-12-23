//! The filter carried by one lineage: a [`KalmanFilter`], plus what the
//! multi-hypothesis tracking needs on top of it.
//!
//! A [`Branch`](super::Branch) tracks one object with a single
//! [`LineageFilter`]: the seeding starts it from a Gauss orbit
//! ([`seed::filter_from_orbit`](super::seed::filter_from_orbit)), and from
//! then on the tracking branches it once per candidate detection
//! ([`PredictedFilter::branch_with`]) plus once for the missed detection
//! ([`PredictedFilter::branch_null`]). The ambiguity lives between the
//! branches, not inside a filter.
//!
//! On top of the [`KalmanFilter`], a lineage filter holds:
//!
//! - the association history (`track_ids`), in chronological order;
//! - a running estimate of the absolute magnitude `H`, which predicts the
//!   apparent magnitude for the photometric terms of the LLR and for the
//!   detection probability of the null branch.
//!
//! # One cycle per visit
//!
//! 1. [`LineageFilter::predict_to`] propagates the Kalman filter to the
//!    visit's epoch, once, into a [`PredictedFilter`] shared by every branch
//!    spawned at that visit (the history is not copied);
//! 2. [`PredictedFilter::search_region`] gives the sky ellipse in which the
//!    candidates are looked for;
//! 3. [`PredictedFilter::branch_with`] gates and updates the filter with one
//!    candidate ([`PredictedFilter::branch_with_innovation`] when the
//!    innovation was already gated); [`PredictedFilter::branch_null`] leaves
//!    it unassociated.
//!
//! The settings (gate, search region, photometry, Kalman tuning) are not
//! stored in the filter: every method that needs them takes a
//! [`FilterModel`].

use nalgebra::{Matrix2, Vector2};
use photom::observation_dataset::{ObsId, observation::Observation};

use crate::{
    engine_config::{kalman_context::KalmanContext, lineage_filter_config::LineageFilterConfig},
    kalman::{
        Innovation, KalmanConfig, KalmanFilter, KalmanFilterSnapshot, Observer, PredictError,
        SkyGaussian, sky::regularize_covariance_2x2,
    },
    logging::LogTarget,
    tracking::{
        association::region::{RadiusStrategy, SearchRegion},
        photometry::{
            implied_absolute_magnitude, phase_correction, predicted_apparent_magnitude,
            update_running_magnitude_estimate,
        },
    },
};

/// Structured log events of the lineage filter's predict/gate/update cycle.
/// See [`crate::logging`] for the `.emit()` pattern. `trace` only: emitted
/// once per candidate, potentially millions of times a night.
pub enum LineageFilterEvent {
    /// The propagation to the visit's epoch failed.
    PredictionFailed { epoch: f64, error: String },
    /// The innovation covariance is not invertible.
    InnovationCovarianceNotInvertible,
    /// The candidate is outside the χ² gate (or its distance is not finite).
    GateRejected { d2: f64, gate_chi2: f64 },
    /// The candidate passed the gate.
    GateOk { d2: f64 },
}

crate::impl_log_target!(
    LineageFilterEvent,
    "lineage_filter",
    "Predict/gate/update cycle of the single Kalman filter carried by each lineage",
    [tracing::Level::TRACE]
);

impl LineageFilterEvent {
    pub fn emit(&self) {
        use LineageFilterEvent::*;
        match self {
            PredictionFailed { epoch, error } => tracing::trace!(
                target: LineageFilterEvent::TARGET, epoch, error, "Lineage filter prediction failed"
            ),
            InnovationCovarianceNotInvertible => tracing::trace!(
                target: LineageFilterEvent::TARGET, "Innovation covariance not invertible"
            ),
            GateRejected { d2, gate_chi2 } => tracing::trace!(
                target: LineageFilterEvent::TARGET, d2, gate_chi2, "Candidate outside the gate"
            ),
            GateOk { d2 } => tracing::trace!(
                target: LineageFilterEvent::TARGET, d2, "Candidate inside the gate"
            ),
        }
    }
}

/// The settings a lineage filter is run with: the Kalman tuning and the
/// lineage-level gate, search-region and photometric settings.
#[derive(Clone, Copy, Debug)]
pub struct FilterModel<'a> {
    /// Kalman tuning (process noise, solver, inflation).
    pub kalman: &'a KalmanConfig,
    /// Gate, search region, phase correction.
    pub lineage: &'a LineageFilterConfig,
}

impl<'a> FilterModel<'a> {
    /// The settings of `kalman_context`'s tuning and `lineage`.
    pub fn new(kalman_context: &'a KalmanContext, lineage: &'a LineageFilterConfig) -> Self {
        Self {
            kalman: &kalman_context.config,
            lineage,
        }
    }
}

/// Why [`PredictedFilter::branch_with`] refused a candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rejection {
    /// The candidate's squared Mahalanobis distance `d2` is above the gate
    /// ([`LineageFilterConfig::gate_chi2`]), or not finite.
    Gated {
        /// Squared Mahalanobis distance of the innovation.
        d2: f64,
    },
    /// The innovation covariance is not invertible.
    Failed,
}

/// The filter of a lineage, with its association history and its
/// absolute-magnitude estimate. See the [module docs](self).
#[derive(Clone)]
pub struct LineageFilter {
    /// Filter state, attributable coordinates.
    kf: KalmanFilter,
    /// Ids of every observation associated so far, in order.
    track_ids: Vec<ObsId>,
    /// Running mean of the absolute magnitude `H` implied by every
    /// associated observation (see [`photometry`](super::photometry));
    /// `None` before the first one is folded in.
    absolute_magnitude_estimate: Option<f64>,
    /// Number of samples folded into `absolute_magnitude_estimate`.
    absolute_magnitude_sample_count: u32,
}

/// Owned, `rkyv`-serializable form of a [`LineageFilter`], for the
/// snapshot.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct LineageFilterSnapshot {
    pub kf: KalmanFilterSnapshot,
    pub track_ids: Vec<ObsId>,
    pub absolute_magnitude_estimate: Option<f64>,
    pub absolute_magnitude_sample_count: u32,
}

impl LineageFilter {
    /// A filter whose history is the single observation `first`, with no
    /// magnitude estimate yet.
    ///
    /// The photometry of `first` is not folded into the magnitude estimate:
    /// [`seed::filter_from_orbit`](super::seed::filter_from_orbit) starts
    /// from the orbit's state, whose distance is only a prior until the
    /// arc's other detections refine it.
    pub fn new(kf: KalmanFilter, first: ObsId) -> Self {
        Self {
            kf,
            track_ids: vec![first],
            absolute_magnitude_estimate: None,
            absolute_magnitude_sample_count: 0,
        }
    }

    /// The Kalman filter.
    pub fn kf(&self) -> &KalmanFilter {
        &self.kf
    }

    /// Association history, in chronological order.
    pub fn track_ids(&self) -> &[ObsId] {
        &self.track_ids
    }

    /// Running estimate of the absolute magnitude `H`, `None` before the
    /// first associated observation.
    pub fn absolute_magnitude_estimate(&self) -> Option<f64> {
        self.absolute_magnitude_estimate
    }

    /// Number of samples in [`Self::absolute_magnitude_estimate`].
    pub fn absolute_magnitude_sample_count(&self) -> u32 {
        self.absolute_magnitude_sample_count
    }

    /// Convert to an owned snapshot (see [`LineageFilterSnapshot`]).
    pub fn to_snapshot(&self) -> LineageFilterSnapshot {
        LineageFilterSnapshot {
            kf: self.kf.to_snapshot(),
            track_ids: self.track_ids.clone(),
            absolute_magnitude_estimate: self.absolute_magnitude_estimate,
            absolute_magnitude_sample_count: self.absolute_magnitude_sample_count,
        }
    }

    /// Rebuild a filter from `snapshot`.
    pub fn from_snapshot(snapshot: LineageFilterSnapshot) -> Self {
        Self {
            kf: KalmanFilter::from_snapshot(&snapshot.kf),
            track_ids: snapshot.track_ids,
            absolute_magnitude_estimate: snapshot.absolute_magnitude_estimate,
            absolute_magnitude_sample_count: snapshot.absolute_magnitude_sample_count,
        }
    }

    /// Propagate the filter to `epoch`, seen from `observer` (its
    /// heliocentric state at `epoch`). Nothing is copied but the Kalman
    /// state: the history and the magnitude estimate stay with `self`.
    ///
    /// # Errors
    ///
    /// The [`PredictError`] of [`KalmanFilter::predict`] (logged at `trace`).
    pub fn predict_to(
        &self,
        kalman: &KalmanConfig,
        epoch: f64,
        observer: &Observer,
    ) -> Result<PredictedFilter<'_>, PredictError> {
        let kf = self.kf.predict(kalman, epoch, observer).map_err(|error| {
            LineageFilterEvent::PredictionFailed {
                epoch,
                error: format!("{error:?}"),
            }
            .emit();
            error
        })?;
        Ok(PredictedFilter { parent: self, kf })
    }

    /// Apparent magnitude predicted at the filter's epoch from the
    /// absolute-magnitude estimate and the filter's geometry; `None` before
    /// the first associated observation.
    ///
    /// The phase term is the one [`PredictedFilter::branch_with`] removes
    /// when it folds a detection in, at this geometry: the two
    /// transformations stay inverses of each other, so the running `H` and
    /// the magnitudes predicted from it do not drift apart.
    pub fn predicted_apparent_magnitude(&self, lineage: &LineageFilterConfig) -> Option<f64> {
        apparent_magnitude(&self.kf, self.absolute_magnitude_estimate?, lineage)
    }
}

/// A [`LineageFilter`] predicted to a visit's epoch: the predicted Kalman
/// filter, the history and magnitude estimate still borrowed from the
/// parent. Every branch spawned at the visit starts from it.
#[derive(Clone)]
pub struct PredictedFilter<'a> {
    parent: &'a LineageFilter,
    kf: KalmanFilter,
}

impl<'a> PredictedFilter<'a> {
    /// The predicted Kalman filter.
    pub fn kf(&self) -> &KalmanFilter {
        &self.kf
    }

    /// The filter this prediction comes from.
    pub fn parent(&self) -> &'a LineageFilter {
        self.parent
    }

    /// Sky region where the next detection is looked for: the predicted
    /// Gaussian `N(μ, S)` of a nominal detection,
    /// `S = H P Hᵀ + diag(obs_noise) + σ_model²·I`, and a cone of χ² size
    /// [`LineageFilterConfig::search_region_chi2`] bounded by
    /// `radius_strategy`.
    ///
    /// The region only bounds where the detections are looked for: each one
    /// is then gated on its own innovation (see
    /// [`candidates`](super::association::candidates)). The cone covers the
    /// gate of every detection whose astrometric error is at most
    /// `obs_noise`, as long as `search_region_chi2 ≥ gate_chi2`.
    ///
    /// # Arguments
    ///
    /// - `kalman` — the Kalman tuning (its model noise).
    /// - `obs_noise` — nominal variance of the astrometric noise on RA and
    ///   Dec, rad².
    /// - `radius_strategy` — how the region's radius is bounded.
    ///
    /// # Returns
    ///
    /// `None` when `S` is not positive definite.
    pub fn search_region(
        &self,
        kalman: &KalmanConfig,
        lineage: &LineageFilterConfig,
        obs_noise: Vector2<f64>,
        radius_strategy: RadiusStrategy,
    ) -> Option<SearchRegion> {
        let model = kalman.model_noise * kalman.model_noise;
        // Regularized like the innovation covariance (see
        // `kalman::sky::regularize_covariance_2x2`), so the cone is built
        // from the same kind of S the gate uses.
        let prediction = SkyGaussian::new(
            self.kf.state()[0],
            self.kf.state()[1],
            regularize_covariance_2x2(
                self.kf.sky_covariance()
                    + Matrix2::from_diagonal(&obs_noise)
                    + Matrix2::identity() * model,
            ),
        )?;
        Some(SearchRegion::new(
            prediction,
            lineage.search_region_chi2,
            radius_strategy,
        ))
    }

    /// Predictive likelihood `N(z; μ, S)` of `obs` under the prediction
    /// ([`Innovation::density`]): the one the branch scoring uses.
    ///
    /// `0` when `S` is singular.
    pub fn predictive_likelihood(&self, kalman: &KalmanConfig, obs: &Observation) -> f64 {
        self.innovation(kalman, obs)
            .map_or(0.0, |innovation| innovation.density())
    }

    /// The innovation of `obs` against the prediction (see [`Innovation`]):
    /// its [`Innovation::d2`] is the statistic of the χ² gate of
    /// [`Self::branch_with`]. `None` when `S` is singular.
    pub fn innovation(&self, kalman: &KalmanConfig, obs: &Observation) -> Option<Innovation> {
        self.kf.innovation(kalman, obs.equ_coord())
    }

    /// Normalized innovation squared `d² = νᵀ S⁻¹ ν` of `obs` (see
    /// [`Self::innovation`]); `None` when `S` is singular.
    pub fn normalized_innovation_squared(
        &self,
        kalman: &KalmanConfig,
        obs: &Observation,
    ) -> Option<f64> {
        self.innovation(kalman, obs)
            .map(|innovation| innovation.d2())
    }

    /// Apparent magnitude predicted at the visit (see
    /// [`LineageFilter::predicted_apparent_magnitude`]).
    pub fn predicted_apparent_magnitude(&self, lineage: &LineageFilterConfig) -> Option<f64> {
        apparent_magnitude(&self.kf, self.parent.absolute_magnitude_estimate?, lineage)
    }

    /// Associate `obs` with the filter: the "observation branch" of the
    /// multi-hypothesis tracking.
    ///
    /// Applies the χ² gate on the innovation (`d2 ≤ gate_chi2`), the Kalman
    /// update, appends `obs` to the history and folds its photometry into
    /// the absolute-magnitude estimate. The innovation is computed once and
    /// serves both the gate and the update.
    ///
    /// # Errors
    ///
    /// [`Rejection::Gated`] when `obs` is outside the gate,
    /// [`Rejection::Failed`] when the innovation covariance is singular.
    pub fn branch_with(
        &self,
        model: FilterModel<'_>,
        obs: &Observation,
    ) -> Result<LineageFilter, Rejection> {
        let innovation = self.innovation(model.kalman, obs).ok_or_else(|| {
            LineageFilterEvent::InnovationCovarianceNotInvertible.emit();
            Rejection::Failed
        })?;
        let d2 = innovation.d2();
        let gate_chi2 = model.lineage.gate_chi2;
        if !d2.is_finite() || d2 > gate_chi2 {
            LineageFilterEvent::GateRejected { d2, gate_chi2 }.emit();
            return Err(Rejection::Gated { d2 });
        }
        LineageFilterEvent::GateOk { d2 }.emit();
        Ok(self.branch_with_innovation(model, obs, &innovation))
    }

    /// Associate `obs` with the filter, its innovation `innovation`
    /// already computed and gated (see
    /// [`find_candidates`](super::association::candidates::find_candidates)):
    /// the Kalman update, `obs` appended to the history and its photometry
    /// folded into the absolute-magnitude estimate.
    pub fn branch_with_innovation(
        &self,
        model: FilterModel<'_>,
        obs: &Observation,
        innovation: &Innovation,
    ) -> LineageFilter {
        let parent = self.parent;
        let mut track_ids = Vec::with_capacity(parent.track_ids.len() + 1);
        track_ids.extend_from_slice(&parent.track_ids);
        track_ids.push(*obs.id());
        let mut branch = LineageFilter {
            kf: self.kf.update(model.kalman, innovation),
            track_ids,
            absolute_magnitude_estimate: parent.absolute_magnitude_estimate,
            absolute_magnitude_sample_count: parent.absolute_magnitude_sample_count,
        };
        branch.fold_absolute_magnitude(obs, model.lineage);
        branch
    }

    /// The "null" (missed-detection) branch: the prediction left
    /// unassociated at this visit. History and magnitude estimate unchanged.
    pub fn branch_null(&self) -> LineageFilter {
        LineageFilter {
            kf: self.kf.clone(),
            ..self.parent.clone()
        }
    }

    /// The prediction as a filter of its own, history copied: what the
    /// filter would be if the visit brought nothing.
    pub fn into_filter(self) -> LineageFilter {
        self.branch_null()
    }
}

impl LineageFilter {
    /// Fold the absolute magnitude implied by `obs` (at the filter's
    /// geometry, phase term removed) into the running estimate.
    fn fold_absolute_magnitude(&mut self, obs: &Observation, lineage: &LineageFilterConfig) {
        let helio = self.kf.to_cartesian().pos;
        let implied = implied_absolute_magnitude(
            obs.photometry().magnitude,
            helio.norm(),
            self.kf.range(),
            phase_correction(
                &helio,
                &self.kf.observer().position,
                lineage.slope_parameter_g,
            ),
        );
        let (mean, count) = update_running_magnitude_estimate(
            self.absolute_magnitude_estimate,
            self.absolute_magnitude_sample_count,
            implied,
        );
        self.absolute_magnitude_estimate = Some(mean);
        self.absolute_magnitude_sample_count = count;
    }
}

/// Apparent magnitude of an object of absolute magnitude
/// `absolute_magnitude` at `kf`'s geometry, phase term included.
fn apparent_magnitude(
    kf: &KalmanFilter,
    absolute_magnitude: f64,
    lineage: &LineageFilterConfig,
) -> Option<f64> {
    let helio = kf.to_cartesian().pos;
    Some(predicted_apparent_magnitude(
        absolute_magnitude,
        helio.norm(),
        kf.range(),
        phase_correction(&helio, &kf.observer().position, lineage.slope_parameter_g),
    ))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::{
        engine_config::lineage_filter_config::LineageFilterConfig,
        kalman::test_support::{ARCSEC, T0, observer_at},
        tracking::test_support::{detection, main_belt_lineage},
    };

    const NEXT: f64 = T0 + 1.0;

    fn predicted(filter: &LineageFilter) -> PredictedFilter<'_> {
        filter
            .predict_to(&KalmanConfig::default(), NEXT, &observer_at(NEXT))
            .expect("the scenario propagates")
    }

    /// A detection `(dra, ddec)` rad away from the prediction, magnitude
    /// `magnitude`.
    fn offset_detection(
        prediction: &PredictedFilter<'_>,
        id: ObsId,
        dra: f64,
        ddec: f64,
        magnitude: f64,
    ) -> Observation {
        let state = prediction.kf().state();
        detection(id, state[0] + dra, state[1] + ddec, NEXT, magnitude)
    }

    #[test]
    fn an_associated_detection_extends_the_history_by_one() {
        let kalman = KalmanConfig::default();
        let lineage = LineageFilterConfig::default();
        let model = FilterModel {
            kalman: &kalman,
            lineage: &lineage,
        };
        let filter = main_belt_lineage(7);
        let prediction = predicted(&filter);
        let obs = offset_detection(&prediction, 8, 0.0, 0.0, 20.0);

        let branch = prediction
            .branch_with(model, &obs)
            .expect("inside the gate");

        assert_eq!(branch.track_ids(), &[7, 8]);
        assert_eq!(branch.absolute_magnitude_sample_count(), 1);
        assert!(branch.absolute_magnitude_estimate().is_some());
        assert_eq!(branch.kf().epoch(), NEXT);
        // The parent is left untouched.
        assert_eq!(filter.track_ids(), &[7]);
        assert_eq!(filter.absolute_magnitude_estimate(), None);
    }

    #[test]
    fn the_null_branch_is_the_bare_prediction() {
        let filter = main_belt_lineage(3);
        let prediction = predicted(&filter);

        let null = prediction.branch_null();

        assert!(null.kf() == prediction.kf());
        assert_eq!(null.track_ids(), filter.track_ids());
        assert_eq!(
            null.absolute_magnitude_estimate(),
            filter.absolute_magnitude_estimate()
        );
        assert_eq!(
            null.absolute_magnitude_sample_count(),
            filter.absolute_magnitude_sample_count()
        );
    }

    #[test]
    fn a_distant_detection_is_gated_out() {
        let kalman = KalmanConfig::default();
        let lineage = LineageFilterConfig::default();
        let model = FilterModel {
            kalman: &kalman,
            lineage: &lineage,
        };
        let filter = main_belt_lineage(1);
        let prediction = predicted(&filter);
        let obs = offset_detection(&prediction, 2, 0.0, 1f64.to_radians(), 20.0);

        match prediction.branch_with(model, &obs) {
            Err(Rejection::Gated { d2 }) => assert!(d2 > lineage.gate_chi2, "d2 = {d2}"),
            Err(other) => panic!("expected a gate rejection, got {other:?}"),
            Ok(_) => panic!("a detection 1° away passed the gate"),
        }
    }

    #[test]
    fn folding_the_magnitude_inverts_the_magnitude_prediction() {
        let kalman = KalmanConfig::default();
        let lineage = LineageFilterConfig::default();
        let model = FilterModel {
            kalman: &kalman,
            lineage: &lineage,
        };
        let filter = main_belt_lineage(1);
        let prediction = predicted(&filter);
        let obs = offset_detection(&prediction, 2, 0.0, 0.0, 19.37);

        let branch = prediction
            .branch_with(model, &obs)
            .expect("inside the gate");

        // A single sample: the estimate is the implied H, and predicting the
        // magnitude back at the same geometry gives the detection's.
        let back = branch
            .predicted_apparent_magnitude(&lineage)
            .expect("one sample folded");
        assert!((back - 19.37).abs() < 1e-9, "{back}");
        assert_eq!(filter.predicted_apparent_magnitude(&lineage), None);
    }

    #[test]
    fn the_snapshot_round_trip_is_exact() {
        let kalman = KalmanConfig::default();
        let lineage = LineageFilterConfig::default();
        let model = FilterModel {
            kalman: &kalman,
            lineage: &lineage,
        };
        let filter = main_belt_lineage(1);
        let prediction = predicted(&filter);
        let obs = offset_detection(&prediction, 2, ARCSEC, -ARCSEC, 20.0);
        let branch = prediction
            .branch_with(model, &obs)
            .expect("inside the gate");

        let back = LineageFilter::from_snapshot(branch.to_snapshot());

        assert!(back.kf() == branch.kf());
        assert_eq!(back.track_ids(), branch.track_ids());
        assert_eq!(
            back.absolute_magnitude_estimate(),
            branch.absolute_magnitude_estimate()
        );
        assert_eq!(
            back.absolute_magnitude_sample_count(),
            branch.absolute_magnitude_sample_count()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// The gate decision is exactly `d2 ≤ gate_chi2` on the innovation
        /// the prediction reports, and an accepted detection is appended to
        /// the history.
        #[test]
        fn the_gate_is_the_innovation_threshold(
            dra in -40.0..40.0f64,
            ddec in -40.0..40.0f64,
            gate_chi2 in 1.0..50.0f64,
        ) {
            let kalman = KalmanConfig::default();
            let lineage = LineageFilterConfig { gate_chi2, ..LineageFilterConfig::default() };
            let model = FilterModel { kalman: &kalman, lineage: &lineage };
            let filter = main_belt_lineage(1);
            let prediction = predicted(&filter);
            let obs = offset_detection(&prediction, 2, dra * ARCSEC, ddec * ARCSEC, 20.0);
            let d2 = prediction
                .normalized_innovation_squared(&kalman, &obs)
                .expect("S is invertible");

            match prediction.branch_with(model, &obs) {
                Ok(branch) => {
                    prop_assert!(d2 <= gate_chi2);
                    prop_assert_eq!(branch.track_ids(), &[1, 2]);
                }
                Err(Rejection::Gated { d2: reported }) => {
                    prop_assert!(d2 > gate_chi2);
                    prop_assert_eq!(reported, d2);
                }
                Err(Rejection::Failed) => prop_assert!(false, "S is invertible"),
            }
        }

        /// `branch_with_innovation` on the innovation the gate used gives
        /// the same filter as `branch_with`.
        #[test]
        fn branching_on_the_innovation_matches_branch_with(
            dra in -5.0..5.0f64,
            ddec in -5.0..5.0f64,
        ) {
            let kalman = KalmanConfig::default();
            let lineage = LineageFilterConfig::default();
            let model = FilterModel { kalman: &kalman, lineage: &lineage };
            let filter = main_belt_lineage(1);
            let prediction = predicted(&filter);
            let obs = offset_detection(&prediction, 2, dra * ARCSEC, ddec * ARCSEC, 20.0);
            let innovation = prediction.innovation(&kalman, &obs).expect("S is invertible");

            let direct = prediction.branch_with(model, &obs).expect("inside the gate");
            let reused = prediction.branch_with_innovation(model, &obs, &innovation);
            prop_assert_eq!(direct.kf().state(), reused.kf().state());
            prop_assert_eq!(direct.kf().covariance(), reused.kf().covariance());
            prop_assert_eq!(direct.track_ids(), reused.track_ids());
            prop_assert_eq!(
                direct.absolute_magnitude_estimate(),
                reused.absolute_magnitude_estimate()
            );
        }

        /// The search region covers the gate: a detection no noisier than
        /// `obs_noise` that passes `d² ≤ gate_chi2` on its own innovation
        /// lies inside the region's ellipse and cone, as long as
        /// `search_region_chi2 ≥ gate_chi2`.
        #[test]
        fn the_search_region_covers_the_gate(
            angle in 0.0..std::f64::consts::TAU,
            depth in 0.0..1.0f64,
            sigma_fraction in 0.0..1.0f64,
            nominal_arcsec in 0.01..1.0f64,
            model_noise_arcsec in 0.0..3.0f64,
            gate_chi2 in 1.0..100.0f64,
            extra_chi2 in 0.0..50.0f64,
        ) {
            let kalman = KalmanConfig {
                model_noise: model_noise_arcsec * ARCSEC,
                ..KalmanConfig::default()
            };
            let lineage = LineageFilterConfig {
                gate_chi2,
                search_region_chi2: gate_chi2 + extra_chi2,
                ..LineageFilterConfig::default()
            };
            let filter = main_belt_lineage(1);
            let prediction = predicted(&filter);
            let nominal = nominal_arcsec * ARCSEC;
            let region = prediction
                .search_region(
                    &kalman,
                    &lineage,
                    Vector2::repeat(nominal * nominal),
                    RadiusStrategy::Covariance,
                )
                .expect("S is positive definite");

            // A detection with error `sigma ≤ nominal`, placed at d² =
            // depth · gate_chi2 of its own innovation: ν = √d² · L u, with
            // S = L Lᵀ and u a unit vector.
            let state = prediction.kf().state();
            let sigma = sigma_fraction * nominal;
            let at = |ra, dec| photom::coordinates::equatorial::EquCoord::new(ra, sigma, dec, sigma);
            let s = prediction
                .kf()
                .innovation(&kalman, &at(state[0], state[1]))
                .expect("S is invertible")
                .covariance();
            let l = s.cholesky().expect("S is positive definite").l();
            let nu = l * Vector2::new(angle.cos(), angle.sin()) * (depth * gate_chi2).sqrt();
            let (ra, dec) = (state[0] + nu[0], state[1] + nu[1]);
            let innovation = prediction.kf().innovation(&kalman, &at(ra, dec)).expect("S is invertible");
            prop_assert!(innovation.d2() <= gate_chi2 * (1.0 + 1e-9));

            let m2 = region.prediction.mahalanobis2(ra, dec);
            prop_assert!(
                m2 <= lineage.search_region_chi2 * (1.0 + 1e-9),
                "inside the gate (d² = {}) but outside the region (m² = {m2})",
                innovation.d2()
            );
            prop_assert!(nu.norm() <= region.radius_rad * (1.0 + 1e-9));
        }
    }
}
