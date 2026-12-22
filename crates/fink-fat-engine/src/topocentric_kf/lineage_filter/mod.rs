//! The Kalman filter carried by one lineage.
//!
//! A [`Branch`](crate::topocentric_kf::branching::Branch) tracks one object
//! with a single topocentric Kalman filter: the seeding starts it from a
//! Gauss orbit ([`from_orbit::filter_from_orbit`]), and from then on the
//! multi-hypothesis tracking branches it once per candidate detection
//! ([`LineageFilter::branch_with`]) plus once for the missed detection
//! ([`LineageFilter::branch_null`]). The ambiguity lives between the
//! branches, not inside a filter.
//!
//! The filter is a [`KFState`] in attributable coordinates, plus what the
//! branching needs on top of it:
//!
//! - the association history (`track_ids`), in chronological order;
//! - a running estimate of the absolute magnitude `H`, which predicts the
//!   apparent magnitude for the photometric terms of the LLR and the
//!   detection probability of the null branch;
//! - the settings of the χ² gate and of the search region
//!   ([`KFBankConfig::gate_chi2`], [`KFBankConfig::search_region_chi2`],
//!   [`KFBankConfig::slope_parameter_g`]).
//!
//! One cycle per visit:
//!
//! 1. [`LineageFilter::predict_to`] propagates the filter to the visit's
//!    epoch, once, shared by every branch spawned at that visit;
//! 2. [`LineageFilter::search_region`] gives the sky ellipse in which the
//!    candidates are looked for;
//! 3. [`LineageFilter::branch_with`] gates and updates the filter with one
//!    candidate, and returns the predictive likelihood `N(z; μ, S)` the LLR
//!    is scored with.

pub mod from_orbit;

use nalgebra::{Matrix2, Vector2, Vector3};
use photom::{
    coordinates::equatorial::EquCoord,
    observation_dataset::{ObsId, observation::Observation},
};

use crate::{
    engine_config::{kalman_context::KalmanContext, kf_bank_config::KFBankConfig},
    error::ObservationJacobianError,
    logging::LogTarget,
    topocentric_kf::{
        branching::detection_probability::{
            implied_absolute_magnitude, phase_correction, predicted_apparent_magnitude,
            update_running_magnitude_estimate,
        },
        kalman_bank::ellipse_region_finder::{
            SearchComponent, SearchRegion, radius_strategy::RadiusStrategy,
            search_region_from_mixture,
        },
        single_kalman::{
            KFState, KFStateSnapshot,
            propagate::PropagateError,
            update::{regularize_covariance_2x2, try_invert_2x2, wrap_angle},
        },
    },
};

/// Structured log events of the lineage filter's predict/gate/update cycle.
/// See [`crate::logging`] for the `.emit()` pattern. `trace` only: emitted
/// once per candidate, potentially millions of times a night.
pub enum LineageFilterEvent {
    /// The propagation to the visit's epoch failed.
    PredictionFailed { epoch: f64, error: String },
    /// The innovation could not be computed.
    InnovationFailed { error: String },
    /// The innovation covariance is not invertible.
    InnovationCovarianceNotInvertible,
    /// The candidate is outside the χ² gate (or its distance is not finite).
    GateRejected { d2: f64, gate_chi2: f64 },
    /// The candidate passed the gate.
    GateOk { d2: f64 },
    /// The Kalman measurement update failed.
    MeasurementUpdateFailed { error: String },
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
            InnovationFailed { error } => tracing::trace!(
                target: LineageFilterEvent::TARGET, error, "Innovation failed"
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
            MeasurementUpdateFailed { error } => tracing::trace!(
                target: LineageFilterEvent::TARGET, error, "Measurement update failed"
            ),
        }
    }
}

/// Why [`LineageFilter::branch_with`] refused a candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rejection {
    /// The candidate's squared Mahalanobis distance `d2` is above the gate
    /// ([`KFBankConfig::gate_chi2`]), or not finite.
    Gated {
        /// Squared Mahalanobis distance of the innovation.
        d2: f64,
    },
    /// The innovation or the measurement update failed numerically.
    Failed,
}

/// The single Kalman filter of a lineage, with its association history and
/// its absolute-magnitude estimate. See the [module docs](self).
///
/// Cloning is cheap: one [`KFState`] and the `track_ids` vector.
#[derive(Clone)]
pub struct LineageFilter<'state_lf, 'config> {
    /// Filter state, attributable coordinates.
    kf: KFState<'state_lf>,
    /// Gate, search-region and photometric settings.
    config: &'config KFBankConfig,
    /// Ids of every observation associated so far, in order.
    track_ids: Vec<ObsId>,
    /// Running mean of the absolute magnitude `H` implied by every
    /// associated observation (see
    /// [`detection_probability`](crate::topocentric_kf::branching::detection_probability));
    /// `None` before the first one is folded in.
    absolute_magnitude_estimate: Option<f64>,
    /// Number of samples folded into `absolute_magnitude_estimate`.
    absolute_magnitude_sample_count: u32,
}

/// Owned, borrow-free snapshot of a [`LineageFilter`], for persisting a
/// [`BranchCollection`](crate::topocentric_kf::branching::BranchCollection)
/// across nights. The [`KalmanContext`] and the [`KFBankConfig`] are not
/// stored: [`LineageFilter::from_snapshot`] takes them back from the caller.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct LineageFilterSnapshot {
    pub kf: KFStateSnapshot,
    pub track_ids: Vec<ObsId>,
    pub absolute_magnitude_estimate: Option<f64>,
    pub absolute_magnitude_sample_count: u32,
}

impl<'state_lf, 'config> LineageFilter<'state_lf, 'config> {
    /// A filter at `kf`'s epoch whose history is the single observation
    /// `first`, with no magnitude estimate yet.
    ///
    /// The photometry of `first` is not folded into the magnitude estimate:
    /// [`from_orbit::filter_from_orbit`] starts from the orbit's state, whose
    /// distance is only a prior until the arc's other detections refine it.
    pub fn new(kf: KFState<'state_lf>, config: &'config KFBankConfig, first: ObsId) -> Self {
        Self {
            kf,
            config,
            track_ids: vec![first],
            absolute_magnitude_estimate: None,
            absolute_magnitude_sample_count: 0,
        }
    }

    /// The filter state.
    pub fn kf(&self) -> &KFState<'state_lf> {
        &self.kf
    }

    /// The gate, search-region and photometric settings.
    pub fn config(&self) -> &'config KFBankConfig {
        self.config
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

    /// Rebuild a filter from `snapshot`, reattaching the caller's
    /// `shared_ctx` and `config`.
    pub fn from_snapshot(
        snapshot: LineageFilterSnapshot,
        shared_ctx: &'state_lf KalmanContext,
        config: &'config KFBankConfig,
    ) -> Self {
        Self {
            kf: snapshot.kf.into_kf_state(shared_ctx),
            config,
            track_ids: snapshot.track_ids,
            absolute_magnitude_estimate: snapshot.absolute_magnitude_estimate,
            absolute_magnitude_sample_count: snapshot.absolute_magnitude_sample_count,
        }
    }

    /// Propagate the filter to `epoch`, seen from the observer at
    /// `(r_obs, v_obs)` (heliocentric, ecliptic J2000). The history and the
    /// magnitude estimate are unchanged: no observation is consumed.
    ///
    /// # Errors
    ///
    /// The [`PropagateError`] of [`KFState::predict`] (logged at `trace`).
    pub fn predict_to(
        &self,
        epoch: f64,
        r_obs: Vector3<f64>,
        v_obs: Vector3<f64>,
    ) -> Result<Self, PropagateError> {
        let kf = self.kf.predict(epoch, r_obs, v_obs).map_err(|error| {
            LineageFilterEvent::PredictionFailed {
                epoch,
                error: format!("{error:?}"),
            }
            .emit();
            error
        })?;
        Ok(Self {
            kf,
            track_ids: self.track_ids.clone(),
            ..*self
        })
    }

    /// Sky region where the next detection is looked for, at the filter's
    /// current epoch (call [`Self::predict_to`] first).
    ///
    /// The single-component case of
    /// [`search_region_from_mixture`]: an ellipse of innovation covariance
    /// `S = H P Hᵀ + diag(obs_noise)` and χ² size
    /// [`KFBankConfig::search_region_chi2`] (deliberately looser than the
    /// update gate, see that function's docs), bounded by `radius_strategy`.
    ///
    /// # Arguments
    ///
    /// - `obs_noise` — variance of the astrometric noise on RA and Dec,
    ///   rad².
    /// - `radius_strategy` — how the region's radius is bounded.
    ///
    /// # Errors
    ///
    /// [`PropagateError`] if the sky covariance cannot be formed.
    pub fn search_region(
        &self,
        obs_noise: Vector2<f64>,
        radius_strategy: RadiusStrategy,
    ) -> Result<SearchRegion, PropagateError> {
        search_region_from_mixture(
            &[(1.0, self.kf.clone())],
            obs_noise,
            radius_strategy,
            self.config.search_region_chi2,
        )
    }

    /// Predictive likelihood `N(z; μ, S)` of `obs` under the filter, before
    /// any update: `μ` the predicted sky position, `S = H P Hᵀ + R` with `R`
    /// the detection's own astrometric variance. This is the `L(z)` term of
    /// the observation LLR
    /// ([`observation_llr_delta`](crate::topocentric_kf::branching::llr_score::observation_llr_delta)).
    ///
    /// `0` when `S` is singular, which scores the candidate as clutter.
    pub fn predictive_likelihood(&self, obs: &Observation) -> f64 {
        let coord = obs.equ_coord();
        self.kf
            .sky_covariance()
            .ok()
            .and_then(|sky| {
                SearchComponent::new(
                    1.0,
                    self.kf.state[0],
                    self.kf.state[1],
                    sky + observation_noise_matrix(coord),
                    0.0,
                )
            })
            .map_or(0.0, |component| {
                component.weighted_density(coord.ra, coord.dec)
            })
    }

    /// Associate `obs` with the filter: the "observation branch" of the
    /// multi-hypothesis tracking.
    ///
    /// The filter must already be at `obs`'s epoch ([`Self::predict_to`]);
    /// this method does not propagate. It applies the χ² gate on the
    /// innovation (`d2 ≤ gate_chi2`), the Kalman update, appends `obs` to
    /// the history and folds its photometry into the absolute-magnitude
    /// estimate.
    ///
    /// # Returns
    ///
    /// The updated filter, and the pre-update predictive likelihood of
    /// `obs` ([`Self::predictive_likelihood`]).
    ///
    /// # Errors
    ///
    /// [`Rejection::Gated`] when `obs` is outside the gate,
    /// [`Rejection::Failed`] when the innovation or the update fails.
    pub fn branch_with(&self, obs: &Observation) -> Result<(Self, f64), Rejection> {
        let likelihood = self.predictive_likelihood(obs);

        let (nu, s) = measurement_innovation(&self.kf, obs).map_err(|error| {
            LineageFilterEvent::InnovationFailed {
                error: format!("{error:?}"),
            }
            .emit();
            Rejection::Failed
        })?;
        let s_inv = try_invert_2x2(&s).ok_or_else(|| {
            LineageFilterEvent::InnovationCovarianceNotInvertible.emit();
            Rejection::Failed
        })?;
        let d2 = (nu.transpose() * s_inv * nu)[(0, 0)];
        if !d2.is_finite() || d2 > self.config.gate_chi2 {
            LineageFilterEvent::GateRejected {
                d2,
                gate_chi2: self.config.gate_chi2,
            }
            .emit();
            return Err(Rejection::Gated { d2 });
        }
        LineageFilterEvent::GateOk { d2 }.emit();

        let kf = self.kf.clone().update(obs).map_err(|error| {
            LineageFilterEvent::MeasurementUpdateFailed {
                error: format!("{error:?}"),
            }
            .emit();
            Rejection::Failed
        })?;

        let mut track_ids = Vec::with_capacity(self.track_ids.len() + 1);
        track_ids.extend_from_slice(&self.track_ids);
        track_ids.push(*obs.id());
        let mut branch = Self {
            kf,
            track_ids,
            ..*self
        };
        branch.fold_absolute_magnitude(obs);
        Ok((branch, likelihood))
    }

    /// The "null" (missed-detection) branch: the filter left unassociated at
    /// this visit. State, history and magnitude estimate are unchanged.
    pub fn branch_null(&self) -> Self {
        self.clone()
    }

    /// Apparent magnitude predicted at the filter's epoch from the
    /// absolute-magnitude estimate and the filter's geometry; `None` before
    /// the first associated observation.
    ///
    /// The phase term is the one [`Self::branch_with`] removes when it folds
    /// a detection in, at this geometry: the two transformations stay
    /// inverses of each other, so the running `H` and the magnitudes
    /// predicted from it do not drift apart.
    pub fn predicted_apparent_magnitude(&self) -> Option<f64> {
        let absolute_magnitude = self.absolute_magnitude_estimate?;
        let helio = self.kf.to_cartesian().pos;
        Some(predicted_apparent_magnitude(
            absolute_magnitude,
            helio.norm(),
            self.kf.state[4],
            phase_correction(&helio, &self.kf.r_obs, self.config.slope_parameter_g),
        ))
    }

    /// Fold the absolute magnitude implied by `obs` (at the filter's
    /// geometry, phase term removed) into the running estimate.
    fn fold_absolute_magnitude(&mut self, obs: &Observation) {
        let helio = self.kf.to_cartesian().pos;
        let implied = implied_absolute_magnitude(
            obs.photometry().magnitude,
            helio.norm(),
            self.kf.state[4],
            phase_correction(&helio, &self.kf.r_obs, self.config.slope_parameter_g),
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

/// Innovation `ν = z − h(x)` (RA wrapped into `(−π, π]`) and its covariance
/// `S = H P Hᵀ + R`, regularized (symmetrized and eigenvalue-floored) so
/// that f64 round-off after many updates does not gate a lineage out.
fn measurement_innovation(
    kf: &KFState,
    obs: &Observation,
) -> Result<(Vector2<f64>, Matrix2<f64>), ObservationJacobianError> {
    let coord = obs.equ_coord();
    let nu = Vector2::new(wrap_angle(coord.ra - kf.state[0]), coord.dec - kf.state[1]);
    let s = regularize_covariance_2x2(kf.sky_covariance()? + observation_noise_matrix(coord));
    Ok((nu, s))
}

/// Diagonal astrometric noise `R` of a detection, rad².
fn observation_noise_matrix(coord: &EquCoord) -> Matrix2<f64> {
    Matrix2::from_diagonal(&Vector2::new(
        coord.ra_error * coord.ra_error,
        coord.dec_error * coord.dec_error,
    ))
}
