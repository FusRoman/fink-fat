//! Multi Object Tracking (MOT) candidate-contamination study.
//!
//! For every trajectory whose lineage can be started the way the seeding
//! starts one (a Gauss orbit of its first nights, see
//! [`filter_from_first_nights`]) and that has at least one observation left
//! after that seed arc, this
//! scans the dataset night by night and counts how many observations fall
//! inside each visit's predicted search region — split into the true
//! observation (if present) and "bad candidates" (everything else, i.e.
//! contamination the association step would have to disambiguate).
//!
//! Prints a dataset-wide aggregate report plus a detailed breakdown of the
//! worst trajectories (highest mean bad-candidates-per-visit).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use ahash::AHashMap;
use anyhow::Result;
use clap::Parser;
use fink_fat_engine::{
    engine_config::{
        EngineConfig, kalman_context::KalmanContext, lineage_filter_config::LineageFilterConfig,
        night_advance_params::NightAdvanceParams,
    },
    kalman::{KalmanConfig, KalmanFilter, sky::wrap_angle},
    seeding::SeedingContext,
    sky_index::{
        bucket::{BucketIndex, build_alert_bucket_index},
        clutter_density::local_clutter_density,
        healpix_binner::HealpixBinner,
    },
    tracking::{
        Branch, PredictedFilter, SiteEphemeris, VisitEphemeris, VisitSettings,
        association::candidates::find_candidates,
        lineage_filter::{FilterModel, Rejection},
        prefilter::{PrefilterPath, Window, lineage_might_be_in_visit, prefilter_path},
        seed::{ARC_NIGHTS, ArcOrbitDetermination, filter_from_first_nights},
        visit::{Visit, group_observations_into_visits},
    },
};
use fink_fat_eval::{
    candidate_filters::{
        CONFIDENT_MIN_REAL_UPDATES, CandidateFilter, DEFAULT_CASCADE, FilterContext, LastAccepted,
        ShadowStats, default_filter_suite, evaluate_filters,
    },
    cli::Cli,
    geometry_cache::ObserverGeometryCache,
    obs_truth::{dedupe_by_epoch, materialize_contiguous_traj},
    population::Population,
    stats::{MetricStats, fmt_stats, metric_stats},
};
use indicatif::{ProgressBar, ProgressStyle};
use photom::{
    NightId, TrajId,
    coordinates::equatorial::EquCoord,
    observation_dataset::{
        ObsDataset, ObsId, iter::MemLayoutObservations, observation::Observation,
    },
};
use rayon::prelude::*;

/// Number of worst trajectories to report in detail.
const N_WORST: usize = 3;

// ── Generic statistics helpers ───────────────────────────────────────────

#[derive(Debug, Default, Clone)]
pub struct Histogram {
    pub edges: Vec<f64>,
    pub counts: Vec<usize>,
}

#[derive(Default, Debug)]
pub struct AggStat<T> {
    pub min: T,
    pub max: T,
    pub median: T,
    pub mean: f64,
    pub std: f64,
    pub histogram: Histogram,
}

impl<T> AggStat<T>
where
    T: Copy + Ord + Into<f64>,
{
    pub fn from_sample(sample: &[T], n_bins: Option<usize>) -> Self {
        let n_bins = n_bins.unwrap_or(50);

        assert!(!sample.is_empty(), "sample must not be empty");
        assert!(n_bins > 0, "n_bins must be > 0");

        let min = *sample.iter().min().unwrap();
        let max = *sample.iter().max().unwrap();

        // mean / std (Welford)
        let mut mean = 0.0;
        let mut m2 = 0.0;
        let mut count = 0.0;
        for &x in sample {
            let x: f64 = x.into();
            count += 1.0;
            let delta = x - mean;
            mean += delta / count;
            let delta2 = x - mean;
            m2 += delta * delta2;
        }
        let std = (m2 / count).sqrt();

        // median (quickselect)
        let mut buf = sample.to_vec();
        let n = buf.len();
        let mid = n / 2;
        buf.select_nth_unstable(mid);
        let hi = buf[mid];
        let median = if n % 2 == 1 {
            hi
        } else {
            *buf[..mid].iter().max().unwrap()
        };

        // histogram
        let histogram = Self::histogram(sample, min.into(), max.into(), n_bins);

        Self {
            min,
            max,
            median,
            mean,
            std,
            histogram,
        }
    }

    fn histogram(sample: &[T], lo: f64, hi: f64, n_bins: usize) -> Histogram {
        let width = (hi - lo) / n_bins as f64;

        let edges: Vec<f64> = (0..=n_bins).map(|i| lo + width * i as f64).collect();

        let mut counts = vec![0usize; n_bins];

        if width == 0.0 {
            counts[0] = sample.len();
            return Histogram { edges, counts };
        }

        for &x in sample {
            let x: f64 = x.into();
            let idx = (((x - lo) / width) as usize).min(n_bins - 1);
            counts[idx] += 1;
        }

        Histogram { edges, counts }
    }
}

use std::fmt;

impl fmt::Display for Histogram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let max_count = self.counts.iter().copied().max().unwrap_or(0);
        const BAR_WIDTH: usize = 30;

        for (i, &count) in self.counts.iter().enumerate() {
            let lo = self.edges[i];
            let hi = self.edges[i + 1];
            let bar_len = (count * BAR_WIDTH).checked_div(max_count).unwrap_or(0);
            let bar = "█".repeat(bar_len);
            writeln!(
                f,
                "  [{lo:>8.2}, {hi:>8.2})  {bar:<width$} {count}",
                width = BAR_WIDTH
            )?;
        }
        Ok(())
    }
}

impl<T: fmt::Display> fmt::Display for AggStat<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "min={}  max={}  median={}  mean={:.3}  std={:.3}",
            self.min, self.max, self.median, self.mean, self.std
        )?;
        write!(f, "{}", self.histogram)
    }
}

// ── Per-visit / per-trajectory stats ─────────────────────────────────────

#[derive(Debug, Default)]
pub struct VisitStat {
    night_id: NightId,
    visit_index: u32,
    true_in_visit: bool,
    n_candidates: u32,
    n_bad: u32,
    /// Candidates surviving the default filter cascade (see
    /// [`fink_fat_eval::candidate_filters`]) — the "after" side of the
    /// before/after per-visit histograms.
    n_candidates_cascade: u32,
    n_bad_cascade: u32,
    /// Whether the true observation (if `true_in_visit`) survived the
    /// cascade — `false` here on a `true_in_visit` visit is a recall loss.
    true_in_visit_cascade: bool,
}

impl VisitStat {
    /// Build from the per-candidate ground-truth flags and the cascade's
    /// keep-mask (both aligned with the visit's candidate list).
    pub fn from_masks(
        night_id: NightId,
        visit_index: usize,
        is_true: &[bool],
        cascade_mask: &[bool],
    ) -> Self {
        let n_candidates = is_true.len() as u32;
        let n_true = is_true.iter().filter(|&&t| t).count() as u32;
        let mut n_candidates_cascade = 0u32;
        let mut n_true_cascade = 0u32;
        for (&truth, &keep) in is_true.iter().zip(cascade_mask) {
            if keep {
                n_candidates_cascade += 1;
                if truth {
                    n_true_cascade += 1;
                }
            }
        }
        Self {
            night_id,
            visit_index: visit_index as u32,
            true_in_visit: n_true > 0,
            n_candidates,
            n_bad: n_candidates - n_true,
            n_candidates_cascade,
            n_bad_cascade: n_candidates_cascade - n_true_cascade,
            true_in_visit_cascade: n_true_cascade > 0,
        }
    }
}

/// Why a specific real observation of a trajectory was (or wasn't)
/// recovered by the MOT candidate search — see [`study_kalman_asteroid`]'s
/// per-night classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MissReason {
    /// Recovered: its `ObsId` turned up in some visit's `CandidateMatch`es.
    Found,
    /// Every visit of that night failed `lineage_might_be_in_visit`'s coarse
    /// prefilter (fixed-radius extrapolation), so no candidate search was
    /// even attempted for the visit that actually contains this observation.
    NoVisitPassedPrefilter,
    /// The visit containing this observation passed the prefilter and was
    /// searched, but the observation didn't pass `find_candidates`'s
    /// gate (`gate_chi2`/`likelihood_threshold`).
    SearchedButNotMatched,
    /// `geometry_cache.get` failed for this observation's night — no
    /// prediction/search could be attempted at all.
    GeometryUnavailable,
    /// Default: the trajectory's walk never reached this observation at all
    /// (the loop ended early — see the [`TruncationReason`] paths in
    /// [`study_kalman_asteroid`] — or the dataset's own night list
    /// ran out first).
    NotReached,
}

impl MissReason {
    fn label(self) -> &'static str {
        match self {
            MissReason::Found => "found (recovered by candidate search)",
            MissReason::NoVisitPassedPrefilter => "no visit passed the coarse prefilter",
            MissReason::SearchedButNotMatched => "visit searched, candidate not matched",
            MissReason::GeometryUnavailable => "geometry/ephemeris unavailable",
            MissReason::NotReached => "never reached (trajectory truncated)",
        }
    }

    /// All variants, in the fixed order used for reporting.
    fn all() -> [MissReason; 5] {
        [
            MissReason::Found,
            MissReason::NoVisitPassedPrefilter,
            MissReason::SearchedButNotMatched,
            MissReason::GeometryUnavailable,
            MissReason::NotReached,
        ]
    }

    /// Index into a `[T; 5]` bucket aligned with [`Self::all`].
    fn bucket_index(self) -> usize {
        match self {
            MissReason::Found => 0,
            MissReason::NoVisitPassedPrefilter => 1,
            MissReason::SearchedButNotMatched => 2,
            MissReason::GeometryUnavailable => 3,
            MissReason::NotReached => 4,
        }
    }
}

/// Classification of one real observation, plus how the Kalman lineage's
/// *canonical* (`branch`, not the per-visit search copy) prediction compared
/// to the truth at that epoch — the geometric "why" behind [`MissReason`]:
/// was the true point just outside a reasonably-sized box (marginal), or was
/// the prediction wildly off (genuine divergence)?
#[derive(Debug, Clone)]
struct ObsOutcome {
    reason: MissReason,
    /// Days since `branch` was last updated with a real observation. `NaN`
    /// for [`MissReason::NotReached`] (never classified).
    dt_since_last_real_update: f64,
    /// Predictive NIS (χ²(2) if well-calibrated) of the true observation
    /// against `branch`'s predicted filter at this epoch. `None` when no
    /// prediction could be computed (`MissReason::GeometryUnavailable`/
    /// `NotReached`, or a degenerate covariance).
    nis: Option<f64>,
    /// Days since the end of `branch`'s seed arc (fixed, unlike
    /// `dt_since_last_real_update`) — the length of the *total* two-body
    /// arc propagated so far, as opposed to just the last gap. `NaN` for
    /// `MissReason::NotReached`.
    arc_span_since_bootstrap_days: f64,
    /// Angular separation (arcsec) between the predicted search region's
    /// center and the true observation's actual sky position.
    separation_arcsec: Option<f64>,
    /// The predicted search region's conservative bounding radius (arcsec)
    /// at this epoch — how big the "box" was.
    region_radius_arcsec: Option<f64>,
    /// Truth-vs-prediction error projected along the filter's predicted
    /// apparent-motion direction — see [`GeometryDiagnostic`].
    along_track_arcsec: Option<f64>,
    /// Truth-vs-prediction error projected perpendicular to the motion
    /// direction — see [`GeometryDiagnostic`].
    cross_track_arcsec: Option<f64>,
    /// How many real observations `branch` had already consumed *before*
    /// this one (`Branch::n_real_updates` at classification time) — lets
    /// the report distinguish "not enough points yet to converge" (misses
    /// concentrated at low values) from "diverges even with an
    /// already-constrained orbit" (misses spread across high values too).
    n_real_updates_so_far: usize,
}

impl ObsOutcome {
    fn not_reached() -> Self {
        Self {
            reason: MissReason::NotReached,
            dt_since_last_real_update: f64::NAN,
            arc_span_since_bootstrap_days: f64::NAN,
            nis: None,
            separation_arcsec: None,
            region_radius_arcsec: None,
            along_track_arcsec: None,
            cross_track_arcsec: None,
            n_real_updates_so_far: 0,
        }
    }
}

/// Why the trajectory's real (`branch`) lineage walk stopped where it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TruncationReason {
    /// Default: the walk consumed every real observation of the trajectory.
    ReachedEnd,
    /// The true observation fell outside the filter's χ² gate
    /// ([`Rejection::Gated`]) — a statistical disagreement between the
    /// filter and the truth.
    CollapsedByGating,
    /// The filter failed to propagate to the observation's epoch — a
    /// solver/geometry edge case, not a statistical disagreement.
    CollapsedByPropagation,
    /// The Kalman update failed numerically ([`Rejection::Failed`]).
    UpdateFailed,
}

impl TruncationReason {
    fn label(self) -> &'static str {
        match self {
            TruncationReason::ReachedEnd => "reached end",
            TruncationReason::CollapsedByGating => "collapsed (gating — real outlier)",
            TruncationReason::CollapsedByPropagation => {
                "collapsed (propagation failure — numerical)"
            }
            TruncationReason::UpdateFailed => "collapsed (update failure — numerical)",
        }
    }

    fn all() -> [TruncationReason; 4] {
        [
            TruncationReason::ReachedEnd,
            TruncationReason::CollapsedByGating,
            TruncationReason::CollapsedByPropagation,
            TruncationReason::UpdateFailed,
        ]
    }

    /// Index into a `[T; 4]` bucket aligned with [`Self::all`].
    fn bucket_index(self) -> usize {
        match self {
            TruncationReason::ReachedEnd => 0,
            TruncationReason::CollapsedByGating => 1,
            TruncationReason::CollapsedByPropagation => 2,
            TruncationReason::UpdateFailed => 3,
        }
    }

    /// The truncation of a refused [`Branch::from_observation`].
    fn from_rejection(rejection: Rejection) -> Self {
        match rejection {
            Rejection::Gated { .. } => TruncationReason::CollapsedByGating,
            Rejection::Failed => TruncationReason::UpdateFailed,
        }
    }
}

/// JSON-serializable mirror of the (`rkyv`-only)
/// `KalmanFilterSnapshot` — same flat fields, built via `.to_snapshot()`, just
/// re-exposed with `serde::Serialize` so a failure case can be dumped to
/// disk without touching `fink-fat-engine`.
#[derive(Debug, Clone, serde::Serialize)]
struct KalmanFilterDump {
    state: [f64; 6],
    /// 6x6 covariance, column-major (36 entries) — `Vec` rather than a
    /// fixed array since `serde`'s array impl doesn't cover this length.
    covariance: Vec<f64>,
    epoch: f64,
    r_obs: [f64; 3],
    v_obs: [f64; 3],
    universal_anomaly: Option<f64>,
    nis_ema: Option<f64>,
}

impl From<&KalmanFilter> for KalmanFilterDump {
    fn from(kf: &KalmanFilter) -> Self {
        let s = kf.to_snapshot();
        Self {
            state: s.state,
            covariance: s.covariance.to_vec(),
            epoch: s.epoch,
            r_obs: s.r_obs,
            v_obs: s.v_obs,
            universal_anomaly: s.universal_anomaly,
            nis_ema: s.nis_ema,
        }
    }
}

/// Everything needed to reconstruct and replay, standalone, the step that
/// stopped a trajectory's lineage: the propagation of its filter to the
/// observation's epoch, or the update with that observation — a
/// reproducible case for a regression test. Captured in the "god-mode"
/// advance block of `study_kalman_asteroid`.
#[derive(Debug, Clone, serde::Serialize)]
struct FailureCaseDump {
    traj_id: String,
    night_id: u32,
    step: usize,
    n_real_updates_so_far: usize,
    /// The real observation the filter was to be updated with.
    observation: Observation,
    /// The filter predicted to `predict_epoch` — `None` when that
    /// propagation is what failed.
    predicted_state: Option<KalmanFilterDump>,
    /// The filter just *before* the `predict_to(predict_epoch,
    /// predict_r_obs, predict_v_obs)` call. Replaying `KalmanFilter::predict`
    /// on it against the same epoch/observer geometry reveals which
    /// `PredictError` variant stopped it (Kepler solver failure, singular
    /// Jacobian, or ρ leaving the sane range).
    pre_predict_state: KalmanFilterDump,
    predict_epoch: f64,
    predict_r_obs: [f64; 3],
    predict_v_obs: [f64; 3],
    filter_config: serde_json::Value,
    /// One entry per real update this trajectory's lineage successfully
    /// consumed *before* the failure, in order — the filter's state right
    /// after each update. Lets a replay tool see the actual trend (did ρ/ρ̇
    /// drift gradually or jump suddenly?) instead of only the final,
    /// already-diverged state.
    state_history: Vec<StateHistoryPoint>,
}

/// One real update's post-update state — see [`FailureCaseDump::state_history`].
#[derive(Debug, Clone, serde::Serialize)]
struct StateHistoryPoint {
    step: usize,
    epoch: f64,
    n_real_updates: usize,
    dt_since_last_real_update: f64,
    state: [f64; 6],
    /// `covariance[(4,4)]` — Var(ρ) right after this update. A value that's
    /// already tiny before ρ starts diverging points at an underestimated
    /// posterior rather than a bad single-step correction.
    p_rho_au2: f64,
    /// `covariance[(5,5)]` — Var(ρ̇), same rationale as `p_rho_au2`.
    p_rho_dot_au2: f64,
    /// Exponentially-smoothed NIS carried on the state. A gradual climb
    /// leading up to the jump is consistent with a genuine (if uncorrected)
    /// statistical drift rather than a single-step numerical bug.
    nis_ema: f64,
    /// `covariance[(4,0)]` — Cov(ρ, α). The Kalman gain's ρ row is
    /// `K[4,:] = P[4, 0:2] · S⁻¹`: it depends on this cross-term, not on
    /// `p_rho_au2` (Var(ρ)) alone, so a large ρ correction next to a modest
    /// `p_rho_au2` points at this (or the ρ↔δ term).
    p_cross_rho_ra: f64,
    /// Largest absolute entry of `covariance - covariance.transpose()` —
    /// should be exactly 0 for a mathematically valid covariance. Nothing
    /// in the propagate/update pipeline symmetrizes the full 6×6 `P`
    /// (only the 2×2 innovation covariance `S` is, in
    /// `regularize_covariance_2x2`) — a nonzero value here is a direct
    /// numerical-bug signal, not just a modeling limitation.
    p_asymmetry: f64,
    /// `covariance[(0,0)]` — Var(α). Together with `p_rho_au2` and
    /// `p_cross_rho_ra` lets a consumer compute the actual ρ↔α correlation
    /// coefficient `p_cross_rho_ra / sqrt(p_rho_au2 * p_ra)` — `|corr| > 1`
    /// would mean `P` is not a mathematically valid covariance (violates
    /// Cauchy-Schwarz), a real numerical bug distinct from mere asymmetry.
    p_ra: f64,
    /// `covariance[(1,1)]` — Var(δ), same rationale as `p_ra` for the ρ↔δ pair.
    p_dec: f64,
    /// `covariance[(4,1)]` — Cov(ρ, δ), the ρ↔δ counterpart of `p_cross_rho_ra`.
    p_cross_rho_dec: f64,
    /// `covariance[(2,2)]` — Var(α̇). Checked for the same collapse-below-
    /// astrometric-noise pattern as `p_ra`/`p_dec` — if confirmed, it would
    /// warrant its own floor (`min_angular_rate_variance_ratio`) alongside
    /// `min_angular_variance_ratio`.
    p_ra_dot: f64,
    /// `covariance[(3,3)]` — Var(δ̇), same rationale as `p_ra_dot`.
    p_dec_dot: f64,
}

/// Reproducible snapshot of the worst (largest `|along_track_arcsec|`)
/// `SearchedButNotMatched` case a trajectory hit with
/// `dt_since_last_real_update < SHORT_DT_THRESHOLD_DAYS` — the regime
/// where the confirmed n-body secular-drift mechanism
/// (`crates/fink-fat-engine/tests/two_body_vs_perturbed_drift.rs`) is too
/// small to be the explanation, so these are candidates for manual
/// inspection of whatever else is going on.
#[derive(Debug, Clone, serde::Serialize)]
struct ShortDtMissDump {
    traj_id: String,
    night_id: u32,
    dt_since_last_real_update: f64,
    arc_span_since_bootstrap_days: f64,
    n_real_updates_so_far: usize,
    along_track_arcsec: f64,
    cross_track_arcsec: Option<f64>,
    nis: Option<f64>,
    /// The true observation the search missed.
    observation: Observation,
    /// The predicted filter at the time of the miss.
    predicted_state: KalmanFilterDump,
}

/// Snapshot of a `SearchedButNotMatched` case at the first or second
/// observation after the seed arc (`step_index` 0 or 1 — position in the
/// trajectory's own `outcomes`, see [`ObsOutcome`]'s doc on why that's not
/// the same thing as `n_real_updates_so_far`), with the predicted filter —
/// to let a step-1-vs-step-2 case pair be inspected by hand right where the
/// tracking takes over from the seeding.
#[derive(Debug, Clone, serde::Serialize)]
struct BootstrapStepDump {
    traj_id: String,
    night_id: u32,
    step_index: usize,
    dt_since_last_real_update: f64,
    arc_span_since_bootstrap_days: f64,
    along_track_arcsec: Option<f64>,
    cross_track_arcsec: Option<f64>,
    nis: Option<f64>,
    observation: Observation,
    predicted_state: KalmanFilterDump,
}

/// One trajectory's MOT contamination study: how many candidates (true +
/// bad) fell inside the predicted search region of every visit the
/// trajectory's Kalman lineage could plausibly be in.
#[derive(Debug)]
pub struct TrajStat {
    traj_id: TrajId,
    n_obs_total: usize,
    n_obs_true: u32,
    n_true_obs_added: u32,
    coverage: f32,
    visit_stat: Vec<VisitStat>,
    /// One entry per real observation in `observations_to_process` order —
    /// see [`ObsOutcome`].
    outcomes: Vec<ObsOutcome>,
    /// Reproducible dump of the collapse, if `stop_reason` is
    /// `CollapsedByPropagation` or `UpdateFailed` — see [`FailureCaseDump`].
    failure_dump: Option<FailureCaseDump>,
    /// Worst short-dt `SearchedButNotMatched` case this trajectory hit —
    /// see [`ShortDtMissDump`].
    short_dt_dump: Option<ShortDtMissDump>,
    /// Snapshots of this trajectory's step-1/step-2
    /// `SearchedButNotMatched` cases, if any — see [`BootstrapStepDump`].
    /// At most 2 entries (one per step).
    bootstrap_step_dumps: Vec<BootstrapStepDump>,
    /// Why the real (`branch`) lineage walk stopped — see
    /// [`TruncationReason`].
    stop_reason: TruncationReason,
    /// Shadow-mode counters of every candidate filter (plus the cascade)
    /// over this trajectory's visits — see
    /// [`fink_fat_eval::candidate_filters`].
    shadow: ShadowStats,
}

impl TrajStat {
    pub fn n_visits(&self) -> usize {
        self.visit_stat.len()
    }

    pub fn n_visits_with_true(&self) -> usize {
        self.visit_stat.iter().filter(|v| v.true_in_visit).count()
    }

    pub fn total_candidates(&self) -> u64 {
        self.visit_stat.iter().map(|v| v.n_candidates as u64).sum()
    }

    pub fn total_bad(&self) -> u64 {
        self.visit_stat.iter().map(|v| v.n_bad as u64).sum()
    }

    /// Mean number of bad (non-true) candidates per visit — `NaN` if the
    /// trajectory produced no visit at all.
    pub fn mean_bad_per_visit(&self) -> f64 {
        if self.visit_stat.is_empty() {
            f64::NAN
        } else {
            self.total_bad() as f64 / self.visit_stat.len() as f64
        }
    }

    /// Percentage of candidates that are bad (non-true) — `NaN` if no
    /// candidate was ever found.
    pub fn bad_candidate_rate_pct(&self) -> f64 {
        let total = self.total_candidates();
        if total == 0 {
            f64::NAN
        } else {
            100.0 * self.total_bad() as f64 / total as f64
        }
    }
}

// ── Per-night precomputation ──────────────────────────────────────────────
//
// `group_observations_into_visits` and `build_alert_bucket_index` depend
// only on a night's observations (never on any trajectory's lineage), so
// they're computed once per night here and shared read-only across the
// per-trajectory parallel loop below, instead of being rebuilt from scratch
// by every trajectory that happens to traverse that night.

struct PrecomputedVisit<'o> {
    visit: Visit<'o>,
    bucket_index: BucketIndex<&'o Observation>,
}

struct PrecomputedNight<'o> {
    night_id: NightId,
    visits: Vec<PrecomputedVisit<'o>>,
}

/// Build one [`PrecomputedNight`] per entry of `night_obs_store`, in the
/// same order, so callers can index `precomputed_nights[i]` for
/// `all_nights[i]` / `night_obs_store[i]`.
///
/// Takes `night_obs_store` (rather than materializing nights itself) so the
/// borrowed `Visit`/`BucketIndex` data returned here can outlive this
/// function call: they borrow from `night_obs_store`'s elements, which the
/// caller keeps alive for as long as the returned `Vec<PrecomputedNight>` is
/// used (see `process_all_trajectories_mot`) — two sibling local bindings,
/// not a self-referential struct.
fn precompute_nights<'o>(
    night_obs_store: &'o [Cow<'o, [Observation]>],
    all_nights: &[NightId],
    visit_epoch_tolerance_days: f64,
    spatial_binner: &HealpixBinner,
) -> Vec<PrecomputedNight<'o>> {
    night_obs_store
        .par_iter()
        .zip(all_nights)
        .map(|(night_obs, night_id)| {
            let refs: Vec<&Observation> = night_obs.iter().collect();
            let visits = group_observations_into_visits(&refs, visit_epoch_tolerance_days);
            let visits = visits
                .into_iter()
                .map(|visit| {
                    let bucket_index = build_alert_bucket_index(
                        visit.observations.iter().copied(),
                        spatial_binner,
                    );
                    PrecomputedVisit {
                        visit,
                        bucket_index,
                    }
                })
                .collect();
            PrecomputedNight {
                night_id: *night_id,
                visits,
            }
        })
        .collect()
}

// ── Dataset-wide driver ──────────────────────────────────────────────────

#[derive(Debug, Default)]
struct MotCounters {
    n_total: usize,
    n_materialize_failed: usize,
    n_too_short: usize,
    n_no_result: usize,
}

enum MotOutcome {
    MaterializeFailed,
    TooShort,
    NoResult,
    Stat(Box<TrajStat>),
}

/// Caps on how many *candidate* dumps (`FailureCaseDump`,
/// `BootstrapStepDump`) get constructed at all during the parallel
/// trajectory scan, shared across every worker via [`DumpBudgets`].
///
/// Only a small, fixed number of these ever get written to disk in the end
/// (`MAX_DUMPED_CASES_PER_REASON`, `MAX_DUMPED_BOOTSTRAP_PAIRS`); without
/// this gate every trajectory that hits the relevant condition built and
/// retained its own dump (a failure dump carries the whole state history)
/// in `TrajStat` until the very end of the run. These caps are a generous
/// multiple of the final on-disk caps (not equal to them) so the post-hoc
/// selection logic in `write_failure_dump_file`/`write_bootstrap_step_dumps`
/// (which needs a candidate pool larger than what it keeps, e.g. to prefer
/// step-1/step-2 pairs over singles) still has a reasonable pool to choose
/// from — the tradeoff accepted here is an approximately-representative
/// sample rather than an exact global ranking.
const DUMP_BUDGET_MULTIPLIER: usize = 10;

/// Per-reason/per-kind atomic budgets, shared read-only-by-reference across
/// the `rayon` parallel scan in [`process_all_trajectories_mot`] — see
/// [`DUMP_BUDGET_MULTIPLIER`].
#[derive(Default)]
struct DumpBudgets {
    propagation_failures: AtomicUsize,
    update_failures: AtomicUsize,
    bootstrap_step_candidates: AtomicUsize,
}

impl DumpBudgets {
    /// Atomically consumes one slot of `counter` if under `cap`; returns
    /// whether the caller may go ahead and build the (expensive) dump.
    fn try_reserve(counter: &AtomicUsize, cap: usize) -> bool {
        counter.fetch_add(1, AtomicOrdering::Relaxed) < cap
    }
}

fn build_progress_bar(n: usize) -> ProgressBar {
    let progress = ProgressBar::new(n as u64);
    progress.set_style(
        ProgressStyle::with_template(
            "{bar:40.cyan/blue} {pos}/{len} trajectories ({percent}%)  elapsed {elapsed_precise}  eta {eta_precise}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar()),
    );
    progress
}

#[allow(clippy::too_many_arguments)]
fn process_one_trajectory_mot(
    traj_id: &TrajId,
    obs_dataset: &ObsDataset,
    engine_config: &EngineConfig,
    context: &KalmanContext,
    filter_config: &LineageFilterConfig,
    seeding_context: &SeedingContext,
    night_map: &AHashMap<ObsId, NightId>,
    traj_map: &AHashMap<ObsId, TrajId>,
    all_nights: &[NightId],
    precomputed_nights: &[PrecomputedNight],
    spatial_binner: &HealpixBinner,
    geometry_cache: &ObserverGeometryCache,
    dump_budgets: &DumpBudgets,
    filter_suite: &[Box<dyn CandidateFilter>],
) -> MotOutcome {
    let Some(traj) = materialize_contiguous_traj(obs_dataset, traj_id) else {
        return MotOutcome::MaterializeFailed;
    };
    if traj.len() < 3 {
        return MotOutcome::TooShort;
    }

    match study_kalman_asteroid(
        &traj,
        traj_id.clone(),
        obs_dataset,
        engine_config,
        context,
        filter_config,
        seeding_context,
        night_map,
        traj_map,
        all_nights,
        precomputed_nights,
        spatial_binner,
        geometry_cache,
        dump_budgets,
        filter_suite,
    ) {
        Some(stat) => MotOutcome::Stat(Box::new(stat)),
        None => MotOutcome::NoResult,
    }
}

/// Run the MOT contamination study on every trajectory of `obs_dataset`
/// whose lineage can be started (Gauss orbit of its first nights, at least
/// one observation left afterwards).
fn process_all_trajectories_mot(
    obs_dataset: &ObsDataset,
    engine_config: &EngineConfig,
    context: &KalmanContext,
    filter_config: &LineageFilterConfig,
    seeding_context: &SeedingContext,
) -> (Vec<TrajStat>, MotCounters) {
    let traj_ids: Vec<TrajId> = obs_dataset
        .iter_traj_id()
        .expect("dataset must expose at least one trajectory")
        .cloned()
        .collect();

    let night_map: AHashMap<ObsId, NightId> = obs_dataset
        .iter_full_night()
        .expect("dataset must expose at least one night")
        .map(|(night_id, obs)| (*obs.id(), night_id))
        .collect();

    let traj_map: AHashMap<ObsId, TrajId> = obs_dataset
        .iter_full_trajectory()
        .expect("dataset must expose at least one trajectory")
        .map(|(traj_id, obs)| (*obs.id(), traj_id))
        .collect();

    let mut all_nights: Vec<NightId> = obs_dataset
        .iter_night_id()
        .expect("dataset must expose at least one night")
        .copied()
        .collect();
    all_nights.sort();

    // Materialized once per night and kept alive for the rest of this
    // function — `precomputed_nights` below borrows from these elements, so
    // `night_obs_store` must outlive it (two sibling locals, not a
    // self-referential struct).
    let night_obs_store: Vec<Cow<[Observation]>> = all_nights
        .iter()
        .map(|n| {
            materialize_contiguous_night(obs_dataset, n)
                .expect("night must materialize: night_id was taken from this same dataset")
        })
        .collect();

    let spatial_binner = HealpixBinner::new(engine_config.healpix_depth);

    // `group_observations_into_visits`/`build_alert_bucket_index` depend
    // only on the night, never on the trajectory — computed once here
    // instead of once per (trajectory, night), which used to be the
    // dominant cost of this scan.
    let precomputed_nights = precompute_nights(
        &night_obs_store,
        &all_nights,
        engine_config.advance_params.visit_epoch_tolerance_days,
        &spatial_binner,
    );

    let geometry_cache = ObserverGeometryCache::build(obs_dataset, context, &traj_ids);

    let progress = build_progress_bar(traj_ids.len());

    let dump_budgets = DumpBudgets::default();
    let filter_suite = default_filter_suite();

    let outcomes: Vec<MotOutcome> = traj_ids
        .par_iter()
        .map(|traj_id| {
            let outcome = process_one_trajectory_mot(
                traj_id,
                obs_dataset,
                engine_config,
                context,
                filter_config,
                seeding_context,
                &night_map,
                &traj_map,
                &all_nights,
                &precomputed_nights,
                &spatial_binner,
                &geometry_cache,
                &dump_budgets,
                &filter_suite,
            );
            progress.inc(1);
            outcome
        })
        .collect();

    progress.finish_and_clear();

    let mut counters = MotCounters::default();
    let mut stats = Vec::with_capacity(outcomes.len());
    for outcome in outcomes {
        counters.n_total += 1;
        match outcome {
            MotOutcome::MaterializeFailed => counters.n_materialize_failed += 1,
            MotOutcome::TooShort => counters.n_too_short += 1,
            MotOutcome::NoResult => counters.n_no_result += 1,
            MotOutcome::Stat(s) => stats.push(*s),
        }
    }

    (stats, counters)
}

/// Cap on how many reproducible failure cases get written per reason — a
/// reason can gather tens of thousands of trajectories; the
/// dataset-wide histogram already reports the real total, these files are
/// just a sample to isolate/replay concrete cases for a regression test.
const MAX_DUMPED_CASES_PER_REASON: usize = 200;

/// Write reproducible cases for the two numerical collapse reasons
/// (`CollapsedByPropagation`: propagation failure; `UpdateFailed`: Kalman
/// update failure) to two JSON Lines files — see [`FailureCaseDump`].
fn write_failure_dumps(stats: &[TrajStat]) {
    write_failure_dump_file(
        stats,
        TruncationReason::CollapsedByPropagation,
        "propagation_failures.jsonl",
    );
    write_failure_dump_file(
        stats,
        TruncationReason::UpdateFailed,
        "update_failures.jsonl",
    );
}

/// How many short-dt `SearchedButNotMatched` cases (dataset-wide top-N by
/// `|along_track_arcsec|`, one candidate per trajectory) to write to
/// `short_dt_not_matched_cases.jsonl` — see [`ShortDtMissDump`].
const MAX_DUMPED_SHORT_DT_CASES: usize = 100;

/// Write the dataset-wide worst short-dt `SearchedButNotMatched` cases —
/// see [`ShortDtMissDump`] and [`print_short_dt_not_matched_diagnostics`].
fn write_short_dt_case_dumps(stats: &[TrajStat]) {
    let mut candidates: Vec<&ShortDtMissDump> = stats
        .iter()
        .filter_map(|s| s.short_dt_dump.as_ref())
        .collect();
    if candidates.is_empty() {
        return;
    }
    candidates.sort_by(|a, b| {
        b.along_track_arcsec
            .abs()
            .partial_cmp(&a.along_track_arcsec.abs())
            .unwrap_or(Ordering::Equal)
    });
    candidates.truncate(MAX_DUMPED_SHORT_DT_CASES);

    let path = "short_dt_not_matched_cases.jsonl";
    let file = match File::create(path) {
        Ok(f) => f,
        Err(e) => {
            println!("  (failed to create {path}: {e})");
            return;
        }
    };
    let mut writer = BufWriter::new(file);

    let mut n_written = 0usize;
    for dump in &candidates {
        if serde_json::to_writer(&mut writer, dump).is_ok() && writer.write_all(b"\n").is_ok() {
            n_written += 1;
        }
    }
    println!(
        "  Wrote {n_written}/{} short-dt SearchedButNotMatched case(s) to {path}",
        stats.iter().filter(|s| s.short_dt_dump.is_some()).count()
    );
}

/// Cap on trajectories dumped by [`write_bootstrap_step_dumps`] — pairs
/// (both step 1 and step 2 missed, so the same lineage can be compared
/// before/after) are prioritized over singles.
const MAX_DUMPED_BOOTSTRAP_PAIRS: usize = 30;

/// Write snapshots of step-1/step-2 `SearchedButNotMatched` cases,
/// prioritizing trajectories where *both* steps were missed (a real
/// same-lineage before/after pair). See [`BootstrapStepDump`].
fn write_bootstrap_step_dumps(stats: &[TrajStat]) {
    let mut pairs: Vec<&TrajStat> = stats
        .iter()
        .filter(|s| s.bootstrap_step_dumps.len() == 2)
        .collect();
    let mut singles: Vec<&TrajStat> = stats
        .iter()
        .filter(|s| s.bootstrap_step_dumps.len() == 1)
        .collect();
    pairs.truncate(MAX_DUMPED_BOOTSTRAP_PAIRS);
    let n_singles = MAX_DUMPED_BOOTSTRAP_PAIRS.saturating_sub(pairs.len());
    singles.truncate(n_singles);

    let all_dumps: Vec<&BootstrapStepDump> = pairs
        .iter()
        .chain(singles.iter())
        .flat_map(|s| s.bootstrap_step_dumps.iter())
        .collect();
    if all_dumps.is_empty() {
        return;
    }

    let path = "bootstrap_step_dumps.jsonl";
    let file = match File::create(path) {
        Ok(f) => f,
        Err(e) => {
            println!("  (failed to create {path}: {e})");
            return;
        }
    };
    let mut writer = BufWriter::new(file);
    let mut n_written = 0usize;
    for dump in &all_dumps {
        if serde_json::to_writer(&mut writer, dump).is_ok() && writer.write_all(b"\n").is_ok() {
            n_written += 1;
        }
    }
    let total_trajs = stats
        .iter()
        .filter(|s| !s.bootstrap_step_dumps.is_empty())
        .count();
    println!(
        "  Wrote {n_written} bootstrap step-1/step-2 case(s) ({} paired trajectories, {} single) \
         to {path}, out of {total_trajs} trajectories with such cases",
        pairs.len(),
        singles.len(),
    );
}

fn write_failure_dump_file(stats: &[TrajStat], reason: TruncationReason, path: &str) {
    let total = stats.iter().filter(|s| s.stop_reason == reason).count();
    if total == 0 {
        return;
    }

    let file = match File::create(path) {
        Ok(f) => f,
        Err(e) => {
            println!("  (failed to create {path}: {e})");
            return;
        }
    };
    let mut writer = BufWriter::new(file);

    let mut n_written = 0usize;
    for s in stats {
        if s.stop_reason != reason || n_written >= MAX_DUMPED_CASES_PER_REASON {
            continue;
        }
        let Some(dump) = &s.failure_dump else {
            continue;
        };
        if serde_json::to_writer(&mut writer, dump).is_ok() && writer.write_all(b"\n").is_ok() {
            n_written += 1;
        }
    }
    let _ = writer.flush();

    println!(
        "  Wrote {n_written}/{total} \"{}\" case(s) to {path}",
        reason.label()
    );
}

/// Study one trajectory: walk the dataset night by night (starting at the
/// night of its first processable observation, stopping as soon as the
/// trajectory's own observations are exhausted), and for every visit the
/// Kalman lineage might plausibly be in, count how many observations
/// (candidates) fall inside the predicted search region — split into the
/// true observation and everything else ("bad" candidates).
///
/// Returns `None` if the lineage could not be started from its seed arc
/// (see [`filter_from_first_nights`]) or that arc left nothing to process.
#[allow(clippy::too_many_arguments)]
fn study_kalman_asteroid(
    traj: &[Observation],
    traj_id: TrajId,
    obs_dataset: &ObsDataset,
    engine_config: &EngineConfig,
    context: &KalmanContext,
    filter_config: &LineageFilterConfig,
    seeding_context: &SeedingContext,
    night_map: &AHashMap<ObsId, NightId>,
    traj_map: &AHashMap<ObsId, TrajId>,
    all_nights: &[NightId],
    precomputed_nights: &[PrecomputedNight],
    spatial_binner: &HealpixBinner,
    geometry_cache: &ObserverGeometryCache,
    dump_budgets: &DumpBudgets,
    filter_suite: &[Box<dyn CandidateFilter>],
) -> Option<TrajStat> {
    let n_obs_total = traj.len();

    let (traj, _n_obs_deduplicated) = dedupe_by_epoch(
        traj,
        engine_config.advance_params.visit_epoch_tolerance_days,
    );
    let traj = traj.as_slice();

    let orbit_determination = ArcOrbitDetermination {
        gauss: seeding_context.gauss(),
        error_model: seeding_context.error_model(),
        iod: &seeding_context.config().iod,
    };
    let seeded = filter_from_first_nights(
        traj,
        |o| night_map.get(o.id()).copied(),
        orbit_determination,
        context,
        filter_config,
    )
    .ok()?;
    let n_seed = seeded.n_arc_detections;

    let observations_to_process = &traj[n_seed..];
    let n_obs = observations_to_process.len() as u32;
    if n_obs == 0 {
        return None;
    }

    // Reverse lookup for classifying a `CandidateMatch` against this
    // trajectory's own (deduplicated, post-bootstrap) observations — also
    // caps credit to `ObsId`s that are actually members of
    // `observations_to_process` (excludes the seed arc and any
    // near-duplicate-epoch alert `dedupe_by_epoch` folded away but which
    // still exists as its own `Observation` in the raw night data used by
    // candidate search), so `n_found <= n_obs` (coverage <= 100%) is true by
    // construction, not just likely.
    let obs_id_to_slot: ahash::AHashMap<ObsId, usize> = observations_to_process
        .iter()
        .enumerate()
        .map(|(i, o)| (*o.id(), i))
        .collect();

    // One classification per real observation — see `ObsOutcome`. Starts
    // `NotReached` and gets overwritten as the walk below actually reaches
    // (or explicitly skips) each one; anything still `NotReached` at the end
    // means the walk broke off before getting there.
    let mut outcomes: Vec<ObsOutcome> = vec![ObsOutcome::not_reached(); n_obs as usize];

    let mut shadow = ShadowStats::new(filter_suite.len());

    let mut branch = Branch::from_seed_orbit(seeded.filter, 0, 0, 0, ARC_NIGHTS);
    // Epoch `branch` was last updated with a *real* observation — the basis
    // for `dt_since_last_real_update`, which lets the report show whether
    // misses correlate with how stale the lineage's last real fix is (the
    // coarse prefilter's search radius is fixed, not `dt`-scaled).
    let last_seed_detection = &traj[n_seed - 1];
    let mut last_real_update_epoch = last_seed_detection.mjd_tt();
    // Sky position/epoch of the last real observation `branch` consumed —
    // the observation-centric anchor for the direction/rate candidate
    // filters (OC-SORT's OCM idea). Starts at the seed arc's last
    // detection, advances with `last_real_update_epoch`.
    let mut last_accepted = {
        let c = last_seed_detection.equ_coord();
        LastAccepted {
            epoch: last_real_update_epoch,
            ra: c.ra,
            dec: c.dec,
        }
    };
    // Fixed (unlike `last_real_update_epoch`, which advances at every real
    // update) — the end of the seed arc, basis for
    // `arc_span_since_bootstrap_days`: how long the two-body arc has been
    // propagating since the seeding handed over, as opposed to
    // `dt_since_last_real_update`'s "since the last fix" gap. A trajectory
    // can have a short last-fix gap while still sitting on a long,
    // drift-prone arc.
    let bootstrap_epoch = last_real_update_epoch;
    let mut stop_reason = TruncationReason::ReachedEnd;
    let mut failure_dump: Option<FailureCaseDump> = None;
    let mut short_dt_dump: Option<ShortDtMissDump> = None;
    let mut bootstrap_step_dumps: Vec<BootstrapStepDump> = Vec::new();
    // Post-update filter state after every real update this lineage has
    // successfully consumed so far — see
    // `StateHistoryPoint`. Cheap (a handful of f64s per real update, and
    // real updates are a small fraction of all steps), kept for every
    // trajectory so it's available regardless of which one ends up needing
    // a `failure_dump`.
    let mut state_history: Vec<StateHistoryPoint> = Vec::new();

    // Index-based instead of a plain iterator, so `nb_true_obs_in_night`
    // (below) can be computed by peeking ahead in the trajectory's own
    // (short) observation list rather than scanning the whole night.
    let mut idx = 0usize;
    let mut current_obs = &observations_to_process[idx];

    let mut vec_visit_stat: Vec<VisitStat> = Vec::new();

    let first_night = *night_map.get(current_obs.id())?;
    let start_idx = all_nights.partition_point(|n| *n < first_night);

    'night_loop: for (step, night_data) in precomputed_nights[start_idx..].iter().enumerate() {
        let night_id = night_data.night_id;
        let epoch = current_obs.mjd_tt();

        // O(1) lookup instead of scanning every observation of the night.
        let night_contains_next_true_obs = night_map.get(current_obs.id()) == Some(&night_id);
        // How many of the trajectory's own upcoming observations share this
        // night — a short walk over the trajectory's own observations (not
        // the whole night). Pure function of `night_map`/`idx`, needed by
        // both the geometry-failure path and the normal path below.
        let nb_true_obs_in_night = if night_contains_next_true_obs {
            count_same_night(observations_to_process, night_map, idx, night_id)
        } else {
            0
        };
        let dt_since_last_real_update = epoch - last_real_update_epoch;
        let arc_span_since_bootstrap_days = epoch - bootstrap_epoch;

        if geometry_cache
            .get(obs_dataset, context, current_obs)
            .is_none()
        {
            // No prediction is possible for this night at all. Classify and
            // skip past this night's true observations (if any) instead of
            // leaving `idx`/`current_obs` stuck forever — previously this
            // silently orphaned every later observation of the trajectory.
            for slot in outcomes.iter_mut().skip(idx).take(nb_true_obs_in_night) {
                slot.reason = MissReason::GeometryUnavailable;
                slot.dt_since_last_real_update = dt_since_last_real_update;
                slot.arc_span_since_bootstrap_days = arc_span_since_bootstrap_days;
                slot.n_real_updates_so_far = branch.n_real_updates;
            }
            idx += nb_true_obs_in_night;
            if idx >= observations_to_process.len() {
                break 'night_loop;
            }
            current_obs = &observations_to_process[idx];
            continue;
        }

        let mut tmp_branch_visit = branch.clone();
        let mut visit_prefilter_passed = vec![false; night_data.visits.len()];

        // Mirrors production's pre-filter (see `prefilter`): the night is cut
        // into windows of `prefilter_window_days` laid end to end from its
        // first resolvable visit, and the branch is followed along the path
        // predicted at both ends of the window holding the visit
        // (`prefilter_path`). The path is predicted again when a visit opens
        // a new window — carrying the previous end knot over, as production
        // does — and when the branch is replaced by a freshly updated one.
        let advance_params = &engine_config.advance_params;
        let settings = VisitSettings {
            filter: FilterModel::new(context, filter_config),
            params: advance_params,
        };
        let window_origin = night_data.visits.iter().find_map(|pv| {
            geometry_cache
                .get(obs_dataset, context, pv.visit.representative_obs)
                .map(|_| pv.visit.epoch)
        });
        let mut prefilter: Option<(Window, PrefilterPath)> = None;
        let mut path_is_stale = false;

        // Each visit gets its own fresh `predict_to`, at *its own* epoch
        // (`pv.visit.epoch`) and observer geometry — never shared across
        // visits. A ZTF night spans ~8h of distinct exposure epochs
        // (`Visit`'s own doc comment); reusing a single per-night epoch
        // here used to propagate the filter to the wrong instant for every
        // visit but the first, silently mismatching the search region
        // against the true observer/object geometry — a spurious
        // along-track offset baked into both the actual candidate search
        // (`not_matched%` itself) and the diagnostics below. Matches
        // production's `NightSession::advance_visit`,
        // which predicts fresh per visit for the same reason.
        for (visit_index, pv) in night_data.visits.iter().enumerate() {
            let Some(window_origin) = window_origin else {
                continue;
            };
            let window = Window::on_grid(
                window_origin,
                advance_params.prefilter_window_days,
                pv.visit.epoch,
            );
            let site = SiteEphemeris::new(obs_dataset, context);
            let observer_at = |epoch| site.observer(pv.visit.representative_obs, epoch);
            let carried = match &prefilter {
                Some((current, _)) if *current == window && !path_is_stale => None,
                Some((_, path)) if !path_is_stale => Some(path.end_knot()),
                _ => Some(None),
            };
            if let Some(carried) = carried {
                let path = prefilter_path(
                    &tmp_branch_visit,
                    window,
                    carried,
                    observer_at(window.start).as_ref(),
                    observer_at(window.end).as_ref(),
                    settings,
                );
                prefilter = Some((window, path));
                path_is_stale = false;
            }
            let (_, path) = prefilter.as_ref().expect("set just above");
            let lineage_in_visit = lineage_might_be_in_visit(
                path,
                &pv.visit,
                &pv.bucket_index,
                advance_params.quick_reject_radius_rad,
                spatial_binner,
            );

            if !lineage_in_visit {
                continue;
            }
            visit_prefilter_passed[visit_index] = true;

            let Some(visit_observer) =
                geometry_cache.get(obs_dataset, context, pv.visit.representative_obs)
            else {
                continue;
            };
            // The visit's prediction borrows its parent: keep the branch as
            // it was before the visit, `tmp_branch_visit` advances below.
            let visit_parent = tmp_branch_visit.clone();
            let Ok(predicted_filter) =
                visit_parent
                    .filter
                    .predict_to(&context.config, pv.visit.epoch, &visit_observer)
            else {
                continue;
            };
            let Some(search_region) = predicted_filter.search_region(
                &context.config,
                filter_config,
                engine_config.advance_params.obs_noise.into(),
                engine_config.advance_params.radius_strategy,
            ) else {
                continue;
            };

            // Same candidate search as `association::associate`, so
            // `not_matched%` measures the engine.
            let candidates = find_candidates(
                &search_region,
                predicted_filter.kf(),
                &context.config,
                &pv.bucket_index,
                spatial_binner,
                filter_config.gate_chi2,
                engine_config.advance_params.likelihood_threshold,
            );

            // Ground-truth flag per candidate (any observation of the same
            // trajectory counts as true — same rule as the contamination
            // counts) + shadow evaluation of the whole filter suite. The
            // filters themselves never see the ground truth.
            let is_true: Vec<bool> = candidates
                .iter()
                .map(|c| traj_map.get(c.observation.id()) == Some(&traj_id))
                .collect();
            // Same clutter background the engine already uses to score
            // spawned branches (`observation_llr_delta` in
            // `association::associate`) — reused here by
            // `TopKGate` to rank candidates one stage earlier.
            let region_center = EquCoord::new(
                search_region.center_ra(),
                0.,
                search_region.center_dec(),
                0.,
            );
            let clutter_density =
                local_clutter_density(&pv.bucket_index, spatial_binner, &region_center);
            let filter_ctx = FilterContext::new(
                &search_region,
                &predicted_filter,
                filter_config,
                Some(last_accepted),
                pv.visit.epoch,
                branch.n_real_updates,
                clutter_density,
                engine_config.advance_params.photometric_sigma_mag,
            );
            let cascade_mask = evaluate_filters(
                filter_suite,
                DEFAULT_CASCADE,
                &filter_ctx,
                &candidates,
                &is_true,
                &mut shadow,
            );

            let visit_stats = VisitStat::from_masks(night_id, visit_index, &is_true, &cascade_mask);

            if night_contains_next_true_obs {
                // `candidates`/`find_candidates` deliberately do NOT
                // filter by ground truth — a real MOT search has no oracle
                // on identity, which is exactly why "bad candidates" exist.
                // The ground-truth comparison happens here instead, via
                // `obs_id_to_slot` (built only from this trajectory's own
                // real observations — see `VisitStat::from_masks`,
                // just above, for the equivalent check used for the
                // per-visit contamination counts).
                for cand in candidates.iter() {
                    let obs = cand.observation;

                    if let Some(&slot) = obs_id_to_slot.get(obs.id())
                        && outcomes[slot].reason == MissReason::NotReached
                    {
                        // Diagnostic against this visit's own freshly
                        // predicted filter (`predicted_filter`, already
                        // propagated to `pv.visit.epoch` — the same epoch
                        // `obs` itself belongs to, since it came from this
                        // visit's candidates).
                        let diag = Some(geometry_diagnostic(
                            &predicted_filter,
                            obs,
                            &context.config,
                            filter_config,
                            &engine_config.advance_params,
                        ));
                        outcomes[slot] = ObsOutcome {
                            reason: MissReason::Found,
                            dt_since_last_real_update,
                            arc_span_since_bootstrap_days,
                            nis: diag.as_ref().and_then(|d| d.nis),
                            separation_arcsec: diag.as_ref().and_then(|d| d.separation_arcsec),
                            region_radius_arcsec: diag
                                .as_ref()
                                .and_then(|d| d.region_radius_arcsec),
                            along_track_arcsec: diag.as_ref().and_then(|d| d.along_track_arcsec),
                            cross_track_arcsec: diag.as_ref().and_then(|d| d.cross_track_arcsec),
                            n_real_updates_so_far: branch.n_real_updates,
                        };

                        if let Ok(new_branch) = Branch::from_observation(
                            &predicted_filter,
                            settings.filter,
                            &tmp_branch_visit,
                            obs,
                            0.,
                            step as u64,
                            step,
                        ) {
                            tmp_branch_visit = new_branch;
                            path_is_stale = true;
                        }
                    }
                }
            }

            vec_visit_stat.push(visit_stats);
        }

        if night_contains_next_true_obs {
            // Classify whatever wasn't found above: did the visit actually
            // containing this observation even pass the coarse prefilter?
            for slot in idx..idx + nb_true_obs_in_night {
                if outcomes[slot].reason != MissReason::NotReached {
                    continue;
                }
                let obs = &observations_to_process[slot];
                let owning_visit = night_data
                    .visits
                    .iter()
                    .position(|pv| pv.visit.observations.iter().any(|o| o.id() == obs.id()));
                let reason = match owning_visit {
                    Some(vi) if visit_prefilter_passed[vi] => MissReason::SearchedButNotMatched,
                    _ => MissReason::NoVisitPassedPrefilter,
                };
                // Diagnostic against a fresh prediction to `obs`'s own
                // epoch/geometry — a multi-observation night must not
                // reuse an earlier observation's epoch here either (same
                // reasoning as the visits loop above).
                let canonical_predicted =
                    geometry_cache
                        .get(obs_dataset, context, obs)
                        .and_then(|observer| {
                            branch
                                .filter
                                .predict_to(&context.config, obs.mjd_tt(), &observer)
                                .ok()
                        });
                let diag = canonical_predicted.as_ref().map(|cp| {
                    geometry_diagnostic(
                        cp,
                        obs,
                        &context.config,
                        filter_config,
                        &engine_config.advance_params,
                    )
                });
                outcomes[slot] = ObsOutcome {
                    reason,
                    dt_since_last_real_update,
                    arc_span_since_bootstrap_days,
                    nis: diag.as_ref().and_then(|d| d.nis),
                    separation_arcsec: diag.as_ref().and_then(|d| d.separation_arcsec),
                    region_radius_arcsec: diag.as_ref().and_then(|d| d.region_radius_arcsec),
                    along_track_arcsec: diag.as_ref().and_then(|d| d.along_track_arcsec),
                    cross_track_arcsec: diag.as_ref().and_then(|d| d.cross_track_arcsec),
                    n_real_updates_so_far: branch.n_real_updates,
                };

                if reason == MissReason::SearchedButNotMatched
                    && dt_since_last_real_update < SHORT_DT_THRESHOLD_DAYS
                    && let Some(along) = diag.as_ref().and_then(|d| d.along_track_arcsec)
                    && short_dt_dump
                        .as_ref()
                        .is_none_or(|d| along.abs() > d.along_track_arcsec.abs())
                    && let Some(cp) = canonical_predicted.as_ref()
                {
                    short_dt_dump = Some(ShortDtMissDump {
                        traj_id: traj_id.to_string(),
                        night_id: night_id.0,
                        dt_since_last_real_update,
                        arc_span_since_bootstrap_days,
                        n_real_updates_so_far: branch.n_real_updates,
                        along_track_arcsec: along,
                        cross_track_arcsec: diag.as_ref().and_then(|d| d.cross_track_arcsec),
                        nis: diag.as_ref().and_then(|d| d.nis),
                        observation: obs.clone(),
                        predicted_state: cp.kf().into(),
                    });
                }

                // Gated the same way as `FailureCaseDump` — see
                // [`DumpBudgets`]'s doc: only `MAX_DUMPED_BOOTSTRAP_PAIRS`
                // trajectories' worth ever get written by
                // `write_bootstrap_step_dumps`.
                if reason == MissReason::SearchedButNotMatched
                    && slot < 2
                    && let Some(cp) = canonical_predicted.as_ref()
                    && DumpBudgets::try_reserve(
                        &dump_budgets.bootstrap_step_candidates,
                        MAX_DUMPED_BOOTSTRAP_PAIRS * 2 * DUMP_BUDGET_MULTIPLIER,
                    )
                {
                    bootstrap_step_dumps.push(BootstrapStepDump {
                        traj_id: traj_id.to_string(),
                        night_id: night_id.0,
                        step_index: slot,
                        dt_since_last_real_update,
                        arc_span_since_bootstrap_days,
                        along_track_arcsec: diag.as_ref().and_then(|d| d.along_track_arcsec),
                        cross_track_arcsec: diag.as_ref().and_then(|d| d.cross_track_arcsec),
                        nis: diag.as_ref().and_then(|d| d.nis),
                        observation: obs.clone(),
                        predicted_state: cp.kf().into(),
                    });
                }
            }

            for _ in 0..nb_true_obs_in_night {
                // A ZTF night spans ~8h of distinct exposure epochs — when a
                // trajectory has several true observations the same night
                // (a normal tracklet), each one needs *its own* epoch and
                // observer geometry, not the first observation's. Reusing a
                // single per-night epoch/geometry for every observation
                // used to propagate the filter to the wrong instant and score
                // it against the wrong observer position — a spurious
                // mismatch the filter absorbed as if it were real
                // information, mostly into the poorly-observed ρ/ρ̇
                // components (erratic Kalman-gain jumps, eventually ρ
                // crossing zero into the ill-conditioned region and
                // diverging outright).
                let Some((obs_epoch, obs_observer)) = geometry_cache
                    .get(obs_dataset, context, current_obs)
                    .map(|observer| (current_obs.mjd_tt(), observer))
                else {
                    // No resolvable geometry for this specific exposure —
                    // skip just this observation rather than corrupt the
                    // branch with another epoch's geometry.
                    idx += 1;
                    if idx >= observations_to_process.len() {
                        break 'night_loop;
                    }
                    current_obs = &observations_to_process[idx];
                    continue;
                };

                // Always a fresh prediction to this specific observation's
                // own epoch — `branch` may have just been updated by a
                // previous iteration of this loop (multiple true
                // observations the same night), and even on the first
                // iteration the filter must be predicted to `current_obs`'s
                // own epoch, not shared across the whole night (see the
                // visits-loop doc above).
                let (obs_r, obs_v) = (obs_observer.position, obs_observer.velocity);
                let failure_dump_of = |predicted: Option<&PredictedFilter<'_>>| FailureCaseDump {
                    traj_id: traj_id.to_string(),
                    night_id: night_id.0,
                    step,
                    n_real_updates_so_far: branch.n_real_updates,
                    observation: current_obs.clone(),
                    predicted_state: predicted.map(|p| p.kf().into()),
                    pre_predict_state: branch.filter.kf().into(),
                    predict_epoch: obs_epoch,
                    predict_r_obs: [obs_r.x, obs_r.y, obs_r.z],
                    predict_v_obs: [obs_v.x, obs_v.y, obs_v.z],
                    filter_config: serde_json::to_value(filter_config)
                        .unwrap_or(serde_json::Value::Null),
                    state_history: state_history.clone(),
                };

                let predicted_filter =
                    match branch
                        .filter
                        .predict_to(&context.config, obs_epoch, &obs_observer)
                    {
                        Ok(predicted) => predicted,
                        Err(_) => {
                            stop_reason = TruncationReason::CollapsedByPropagation;
                            if DumpBudgets::try_reserve(
                                &dump_budgets.propagation_failures,
                                MAX_DUMPED_CASES_PER_REASON * DUMP_BUDGET_MULTIPLIER,
                            ) {
                                failure_dump = Some(failure_dump_of(None));
                            }
                            break 'night_loop;
                        }
                    };

                let new_branch = match Branch::from_observation(
                    &predicted_filter,
                    FilterModel::new(context, filter_config),
                    &branch,
                    current_obs,
                    0.,
                    step as u64,
                    step,
                ) {
                    Ok(new_branch) => new_branch,
                    Err(rejection) => {
                        stop_reason = TruncationReason::from_rejection(rejection);
                        // Gated by a shared budget *before* building the
                        // dump (it clones `state_history`) — see
                        // [`DumpBudgets`]. A gated observation is a
                        // statistical disagreement, not worth a replay case.
                        if let Rejection::Failed = rejection
                            && DumpBudgets::try_reserve(
                                &dump_budgets.update_failures,
                                MAX_DUMPED_CASES_PER_REASON * DUMP_BUDGET_MULTIPLIER,
                            )
                        {
                            failure_dump = Some(failure_dump_of(Some(&predicted_filter)));
                        }
                        break 'night_loop;
                    }
                };
                branch = new_branch;

                let kf = branch.filter.kf();
                let p = kf.covariance();
                let x = kf.state();
                state_history.push(StateHistoryPoint {
                    step,
                    epoch: obs_epoch,
                    n_real_updates: branch.n_real_updates,
                    dt_since_last_real_update: obs_epoch - last_real_update_epoch,
                    state: [x[0], x[1], x[2], x[3], x[4], x[5]],
                    p_rho_au2: p[(4, 4)],
                    p_rho_dot_au2: p[(5, 5)],
                    nis_ema: kf.nis_ema().unwrap_or(f64::NAN),
                    p_cross_rho_ra: p[(4, 0)],
                    p_asymmetry: (p - p.transpose())
                        .iter()
                        .fold(0.0f64, |acc, v| acc.max(v.abs())),
                    p_ra: p[(0, 0)],
                    p_dec: p[(1, 1)],
                    p_cross_rho_dec: p[(4, 1)],
                    p_ra_dot: p[(2, 2)],
                    p_dec_dot: p[(3, 3)],
                });
                last_real_update_epoch = current_obs.mjd_tt();
                let c = current_obs.equ_coord();
                last_accepted = LastAccepted {
                    epoch: last_real_update_epoch,
                    ra: c.ra,
                    dec: c.dec,
                };

                idx += 1;
                if idx >= observations_to_process.len() {
                    break 'night_loop;
                }
                current_obs = &observations_to_process[idx];
            }
        }
    }

    let n_found = outcomes
        .iter()
        .filter(|o| o.reason == MissReason::Found)
        .count() as u32;
    let traj_coverage = (n_found as f32 / n_obs as f32) * 100.;

    Some(TrajStat {
        traj_id,
        n_obs_total,
        n_obs_true: n_obs,
        n_true_obs_added: n_found,
        coverage: traj_coverage,
        visit_stat: vec_visit_stat,
        outcomes,
        failure_dump,
        short_dt_dump,
        bootstrap_step_dumps,
        stop_reason,
        shadow,
    })
}

/// Outcome of [`geometry_diagnostic`] — the geometric "how far off" numbers
/// for one (predicted filter, true observation) pair.
struct GeometryDiagnostic {
    nis: Option<f64>,
    separation_arcsec: Option<f64>,
    region_radius_arcsec: Option<f64>,
    /// Component of `truth - predicted_center` along the filter's predicted
    /// apparent-motion direction (tangent-plane, `cos(dec)` de-projected).
    /// Positive = truth is ahead of the prediction along its own track.
    /// `None` whenever `separation_arcsec` is (degenerate region or
    /// zero-norm velocity).
    along_track_arcsec: Option<f64>,
    /// Component of `truth - predicted_center` perpendicular to the
    /// apparent-motion direction. Large `cross_track` relative to
    /// `along_track` points at a mismodeled motion *direction* (bad
    /// `(ρ, ρ̇)`, bad orbital-plane orientation); large `along_track`
    /// relative to `cross_track` points at a mismodeled motion *rate*
    /// (process noise / propagation timing) instead.
    cross_track_arcsec: Option<f64>,
}

/// Decompose `truth - center` (both in radians) into along-track/cross-track
/// arcsec components relative to the tangent-plane motion direction
/// `(ra_dot * cos(dec), dec_dot)`. `None` if the motion direction is
/// degenerate (zero norm).
fn along_cross_track_arcsec(
    center_ra: f64,
    center_dec: f64,
    obs: &Observation,
    ra_dot: f64,
    dec_dot: f64,
    mean_dec: f64,
) -> Option<(f64, f64)> {
    let vx = ra_dot * mean_dec.cos();
    let vy = dec_dot;
    let v_norm = (vx * vx + vy * vy).sqrt();
    // Also rejects a NaN norm (NaN is unordered, hence not `Greater`).
    if v_norm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let (ux, uy) = (vx / v_norm, vy / v_norm);

    let truth = obs.equ_coord();
    let dx = wrap_angle(truth.ra - center_ra) * center_dec.cos();
    let dy = truth.dec - center_dec;

    let along_rad = dx * ux + dy * uy;
    let cross_rad = -dx * uy + dy * ux;
    use outfit::constants::RAD2ARC;
    Some((along_rad * RAD2ARC, cross_rad * RAD2ARC))
}

/// How far was `obs` (a real observation) from what `predicted_filter`
/// (already predicted to `obs`'s epoch — see callers) expected? The search
/// region is the engine's own ([`PredictedFilter::search_region`]), and so is
/// the pre-update NIS ([`PredictedFilter::normalized_innovation_squared`]).
fn geometry_diagnostic(
    predicted_filter: &PredictedFilter<'_>,
    obs: &Observation,
    kalman: &KalmanConfig,
    filter_config: &LineageFilterConfig,
    advance_params: &NightAdvanceParams,
) -> GeometryDiagnostic {
    let state = predicted_filter.kf().state();
    let nis = predicted_filter.normalized_innovation_squared(kalman, obs);

    let region = predicted_filter.search_region(
        kalman,
        filter_config,
        advance_params.obs_noise.into(),
        advance_params.radius_strategy,
    );
    let separation_arcsec = region.as_ref().map(|r| {
        let center = EquCoord::new(r.center_ra(), 0., r.center_dec(), 0.);
        center.angular_separation(obs.equ_coord()).to_degrees() * 3600.0
    });
    let region_radius_arcsec = region.as_ref().map(|r| r.radius_rad.to_degrees() * 3600.0);

    let (along_track_arcsec, cross_track_arcsec) = region
        .as_ref()
        .and_then(|r| {
            along_cross_track_arcsec(
                r.center_ra(),
                r.center_dec(),
                obs,
                state[2],
                state[3],
                state[1],
            )
        })
        .map_or((None, None), |(a, c)| (Some(a), Some(c)));

    GeometryDiagnostic {
        nis,
        separation_arcsec,
        region_radius_arcsec,
        along_track_arcsec,
        cross_track_arcsec,
    }
}

/// Whether the filter had consumed enough real updates, when `o` was
/// classified, for its motion estimate to be trusted — the same threshold as
/// the confident-only candidate filters.
fn is_confident_outcome(o: &ObsOutcome) -> bool {
    o.n_real_updates_so_far >= CONFIDENT_MIN_REAL_UPDATES
}

/// How many of `observations_to_process[idx..]` share `night_id` — a short
/// walk over the trajectory's own (typically tiny) observation list.
fn count_same_night(
    observations_to_process: &[Observation],
    night_map: &AHashMap<ObsId, NightId>,
    idx: usize,
    night_id: NightId,
) -> usize {
    let mut n = 0usize;
    while idx + n < observations_to_process.len()
        && night_map.get(observations_to_process[idx + n].id()) == Some(&night_id)
    {
        n += 1;
    }
    n
}

// ── Night materialization ───────────────────────────────────────────────

/// The observations of `night_id` as a contiguous slice, cloned only when
/// the dataset stores them split across non-adjacent memory; `None` when
/// `obs_dataset` has no such night.
fn materialize_contiguous_night<'o>(
    obs_dataset: &'o ObsDataset,
    night_id: &NightId,
) -> Option<Cow<'o, [Observation]>> {
    Some(match obs_dataset.materialize_night(night_id)? {
        MemLayoutObservations::Contiguous(slice) => Cow::Borrowed(slice),
        MemLayoutObservations::Split(vec_obs) => {
            Cow::Owned(vec_obs.iter().map(|o| (*o).clone()).collect())
        }
    })
}

// ── Reporting ─────────────────────────────────────────────────────────────

fn print_mot_run_counters(counters: &MotCounters, n_trackable: usize) {
    println!("\n=== MOT dataset-wide run summary ===");
    println!(
        "  Trajectories scanned                  : {}",
        counters.n_total
    );
    println!(
        "  Too short (< 3 obs)                    : {}",
        counters.n_too_short
    );
    println!(
        "  Failed to materialize                  : {}",
        counters.n_materialize_failed
    );
    println!(
        "  Seed arc failed / no processable obs   : {}",
        counters.n_no_result
    );
    println!("  Trackable by a lineage filter          : {n_trackable}");
}

fn print_metric_row(name: &str, stats: &MetricStats) {
    println!("  {name:<34} {}", fmt_stats(stats));
}

// ── Miss-reason diagnostics: why coverage is low ────────────────────────

/// Print the dataset-wide breakdown of [`MissReason`] over every real
/// observation of every trackable trajectory — answers "where is the MOT
/// re-association actually losing true observations?" as opposed to just
/// the aggregate coverage percentage.
fn print_miss_reason_histogram(stats: &[TrajStat]) {
    let mut counts = [0u64; 5];
    let mut total = 0u64;
    for s in stats {
        for o in &s.outcomes {
            counts[o.reason.bucket_index()] += 1;
            total += 1;
        }
    }

    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] Why true observations were (not) recovered — {total} real observations");
    println!("{sep}");
    if total == 0 {
        println!("  (no real observation processed)");
        return;
    }
    for reason in MissReason::all() {
        let count = counts[reason.bucket_index()];
        println!(
            "  {:<48} {:>10}  ({:>5.1}%)",
            reason.label(),
            count,
            100.0 * count as f64 / total as f64
        );
    }
}

/// Print the dataset-wide breakdown of [`TruncationReason`] over every
/// trackable trajectory — answers "the trajectories that die, why do they
/// die?" (as opposed to [`print_miss_reason_histogram`], which is about
/// individual missed *observations*, not whole trajectories).
fn print_truncation_reason_histogram(stats: &[TrajStat]) {
    let mut counts = [0u64; 4];
    for s in stats {
        counts[s.stop_reason.bucket_index()] += 1;
    }
    let total = stats.len() as u64;

    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] Why trajectories stop early — {total} trackable trajectories");
    println!("{sep}");
    for reason in TruncationReason::all() {
        let count = counts[reason.bucket_index()];
        println!(
            "  {:<48} {:>10}  ({:>5.1}%)",
            reason.label(),
            count,
            100.0 * count as f64 / total.max(1) as f64
        );
    }
}

/// Number of leading steps after the seed arc tracked individually by
/// [`print_miss_reason_by_step`] before folding the rest into one overflow
/// bucket.
const MISS_REASON_STEP_BUCKET_DEPTH: usize = 30;

/// Print [`MissReason`] counts bucketed by "steps since the seed arc"
/// (0-based position within `observations_to_process`) — answers "is the
/// loss concentrated right after the seeding hands over (filter still
/// loosely constrained) or spread evenly across the whole arc?".
fn print_miss_reason_by_step(stats: &[TrajStat]) {
    let mut buckets = vec![[0u64; 5]; MISS_REASON_STEP_BUCKET_DEPTH + 1];

    for s in stats {
        for (i, o) in s.outcomes.iter().enumerate() {
            buckets[i.min(MISS_REASON_STEP_BUCKET_DEPTH)][o.reason.bucket_index()] += 1;
        }
    }

    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] Miss reasons by steps since the seed arc");
    println!("{sep}");
    println!(
        "  {:>6}  {:>10}  {:>8}  {:>10}  {:>10}  {:>8}  {:>10}",
        "step", "n_samples", "found%", "no_prefilt%", "not_matched%", "no_geom%", "not_reach%"
    );
    for (i, counts) in buckets.iter().enumerate() {
        let n: u64 = counts.iter().sum();
        if n == 0 {
            continue;
        }
        let label = if i >= MISS_REASON_STEP_BUCKET_DEPTH {
            format!("{MISS_REASON_STEP_BUCKET_DEPTH}+")
        } else {
            (i + 1).to_string()
        };
        let pct = |c: u64| 100.0 * c as f64 / n as f64;
        println!(
            "  {:>6}  {:>10}  {:>8.1}  {:>10.1}  {:>10.1}  {:>8.1}  {:>10.1}",
            label,
            n,
            pct(counts[MissReason::Found.bucket_index()]),
            pct(counts[MissReason::NoVisitPassedPrefilter.bucket_index()]),
            pct(counts[MissReason::SearchedButNotMatched.bucket_index()]),
            pct(counts[MissReason::GeometryUnavailable.bucket_index()]),
            pct(counts[MissReason::NotReached.bucket_index()]),
        );
    }
    println!("{sep}");
}

/// Print, for each classifiable [`MissReason`], the distribution of:
/// - `dt_since_last_real_update` (days) — if the coarse prefilter's *fixed*
///   search radius is the dominant cause of
///   [`MissReason::NoVisitPassedPrefilter`], its median `dt` should be
///   visibly larger than [`MissReason::Found`]'s;
/// - predictive NIS — χ²(2) if well-calibrated (expected ≈ 2.0); the
///   configured chi-square gate (`gate_chi2`, 23.0 in the active config) is
///   the rough boundary between "marginal" and "the orbit has genuinely
///   diverged";
/// - the angular separation (arcsec) between the true observation and what
///   `branch`'s own prediction expected;
/// - the predicted search region's radius (arcsec) at that epoch;
/// - separation/radius — "how many box-widths away was the truth";
/// - how many real observations `branch` had already consumed before this
///   one — misses concentrated at low values mean "not enough points yet
///   to converge"; misses spread across high values too mean the lineage
///   diverges even once well-constrained.
///
/// This is the geometric "how far off" complement to
/// [`print_miss_reason_histogram`]'s "how often".
/// Print the distribution of the predictive NIS of every true observation
/// a prediction was computed for (found or gated out), against the χ²(2)
/// it follows when the filter's `S` is consistent: overall and by how many
/// real updates the branch had consumed. A NIS well below χ²(2) means `S`
/// is overestimated; well above, underestimated. Run with a wide
/// `gate_chi2` so the distribution is not truncated by the gate.
fn print_nis_calibration(stats: &[TrajStat]) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] NIS calibration of the true observations (χ²(2) if S is consistent)");
    println!("{sep}");
    println!(
        "  {:<22} {:>9} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
        "", "n", "mean", "median", "p90", "p99", ">5.99", ">9.21"
    );
    println!(
        "  {:<22} {:>9} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.2}% {:>7.2}%",
        "χ²(2) reference", "", 2.0, 1.386, 4.605, 9.210, 5.0, 1.0
    );
    let bins: [(&str, usize, usize); 4] = [
        ("all", 0, usize::MAX),
        ("updates < 6", 0, 6),
        ("updates 6–19", 6, 20),
        ("updates ≥ 20", 20, usize::MAX),
    ];
    for (label, lo, hi) in bins {
        let mut nis: Vec<f64> = stats
            .iter()
            .flat_map(|s| s.outcomes.iter())
            .filter(|o| (lo..hi).contains(&o.n_real_updates_so_far))
            .filter_map(|o| o.nis)
            .filter(|v| v.is_finite())
            .collect();
        if nis.is_empty() {
            continue;
        }
        nis.sort_by(f64::total_cmp);
        let n = nis.len();
        let quantile = |q: f64| nis[((q * (n - 1) as f64).round() as usize).min(n - 1)];
        let mean = nis.iter().sum::<f64>() / n as f64;
        let above = |t: f64| 100.0 * nis.iter().filter(|&&v| v > t).count() as f64 / n as f64;
        println!(
            "  {:<22} {:>9} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.2}% {:>7.2}%",
            label,
            n,
            mean,
            quantile(0.5),
            quantile(0.9),
            quantile(0.99),
            above(5.991),
            above(9.210)
        );
    }
}

fn print_geometry_diagnostics_by_reason(stats: &[TrajStat]) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] Kalman prediction vs. truth, by outcome");
    println!("{sep}");

    for reason in [
        MissReason::Found,
        MissReason::NoVisitPassedPrefilter,
        MissReason::SearchedButNotMatched,
        MissReason::GeometryUnavailable,
    ] {
        println!("\n  ── {} ──", reason.label());

        let outcomes: Vec<&ObsOutcome> = stats
            .iter()
            .flat_map(|s| s.outcomes.iter())
            .filter(|o| o.reason == reason)
            .collect();
        if outcomes.is_empty() {
            println!("    (none)");
            continue;
        }

        let dt: Vec<f64> = outcomes
            .iter()
            .map(|o| o.dt_since_last_real_update)
            .filter(|v| v.is_finite())
            .collect();
        let n_real_updates: Vec<f64> = outcomes
            .iter()
            .map(|o| o.n_real_updates_so_far as f64)
            .collect();
        let nis: Vec<f64> = outcomes.iter().filter_map(|o| o.nis).collect();
        let sep_arcsec: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.separation_arcsec)
            .collect();
        let radius_arcsec: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.region_radius_arcsec)
            .collect();
        let ratio: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| match (o.separation_arcsec, o.region_radius_arcsec) {
                (Some(s), Some(r)) if r > 0.0 => Some(s / r),
                _ => None,
            })
            .collect();
        let along_track: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.along_track_arcsec)
            .collect();
        let cross_track: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.cross_track_arcsec)
            .collect();
        let along_over_cross: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| match (o.along_track_arcsec, o.cross_track_arcsec) {
                (Some(a), Some(c)) if c.abs() > 0.0 => Some(a.abs() / c.abs()),
                _ => None,
            })
            .collect();

        if !dt.is_empty() {
            print_metric_row("Days since last real update", &metric_stats(&dt, |v| *v));
        }
        print_metric_row(
            "Real updates consumed so far",
            &metric_stats(&n_real_updates, |v| *v),
        );
        if !nis.is_empty() {
            print_metric_row(
                "Predictive NIS (χ²(2), exp. ≈2.0)",
                &metric_stats(&nis, |v| *v),
            );
        }
        if !sep_arcsec.is_empty() {
            print_metric_row(
                "Separation truth ↔ predicted center (\")",
                &metric_stats(&sep_arcsec, |v| *v),
            );
        }
        if !radius_arcsec.is_empty() {
            print_metric_row(
                "Predicted region radius (\")",
                &metric_stats(&radius_arcsec, |v| *v),
            );
        }
        if !ratio.is_empty() {
            print_metric_row(
                "Separation / region radius (>1 = outside box)",
                &metric_stats(&ratio, |v| *v),
            );
        }
        if !along_track.is_empty() {
            print_metric_row(
                "Along-track error (\", signed)",
                &metric_stats(&along_track, |v| *v),
            );
        }
        if !cross_track.is_empty() {
            print_metric_row(
                "Cross-track error (\", signed)",
                &metric_stats(&cross_track, |v| *v),
            );
        }
        // Confident = the filter has consumed enough real updates for its
        // motion to be trusted — separates "missing physics" (a bias that
        // persists once converged) from "fit not converged yet".
        let is_confident = is_confident_outcome;
        let along_track_confident: Vec<f64> = outcomes
            .iter()
            .filter(|o| is_confident(o))
            .filter_map(|o| o.along_track_arcsec)
            .collect();
        let along_track_unconverged: Vec<f64> = outcomes
            .iter()
            .filter(|o| !is_confident(o))
            .filter_map(|o| o.along_track_arcsec)
            .collect();

        if !along_over_cross.is_empty() {
            print_metric_row(
                "|Along| / |cross| (>1 = along-track dominated)",
                &metric_stats(&along_over_cross, |v| *v),
            );
        }
        if !along_track_confident.is_empty() {
            print_metric_row(
                &format!(
                    "  Along-track (\"), confident filter (>={CONFIDENT_MIN_REAL_UPDATES} updates)"
                ),
                &metric_stats(&along_track_confident, |v| *v),
            );
        }
        if !along_track_unconverged.is_empty() {
            print_metric_row(
                "  Along-track (\"), unconverged filter",
                &metric_stats(&along_track_unconverged, |v| *v),
            );
        }
    }
    println!("{sep}");
}

/// Break `SearchedButNotMatched`'s along-track bias down by orbital-class
/// population (see [`Population`]) — a genuine unmodeled-perturbation
/// secular drift should correlate with dynamical exposure to planetary
/// perturbations (heliocentric distance, eccentricity, resonance
/// proximity) and therefore hit some populations harder than others; a
/// fit-convergence issue has no particular reason to follow this
/// breakdown. Empty (or all-`Unknown`) when `--ground-truth` wasn't
/// passed — `traj_population` is then an empty map and every trajectory
/// classifies as [`Population::Unknown`].
fn print_along_track_bias_by_population(
    stats: &[TrajStat],
    traj_population: &AHashMap<TrajId, Population>,
) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] SearchedButNotMatched along-track bias, by orbital-class population");
    println!("{sep}");

    for population in Population::all() {
        let along_track: Vec<f64> = stats
            .iter()
            .filter(|s| {
                traj_population
                    .get(&s.traj_id)
                    .copied()
                    .unwrap_or(Population::Unknown)
                    == population
            })
            .flat_map(|s| s.outcomes.iter())
            .filter(|o| o.reason == MissReason::SearchedButNotMatched)
            .filter_map(|o| o.along_track_arcsec)
            .collect();

        if along_track.is_empty() {
            continue;
        }
        println!(
            "  {:<24} n={:<8} {}",
            population.label(),
            along_track.len(),
            fmt_stats(&metric_stats(&along_track, |v| *v))
        );
    }
    println!("{sep}");
}

/// `dt_since_last_real_update` threshold (days) below which the n-body
/// secular-drift mechanism confirmed in
/// `crates/fink-fat-engine/tests/two_body_vs_perturbed_drift.rs` is far
/// too small (<2" at 30 days for NEO/MBA) to explain the along-track bias
/// observed in `mot_analysis` — cases under this threshold need a
/// different (or differently-triggered) explanation. See
/// [`print_short_dt_not_matched_diagnostics`].
const SHORT_DT_THRESHOLD_DAYS: f64 = 30.0;

/// Bucket a raw `f64` sample into a [`Histogram`] — like
/// [`AggStat::from_sample`]'s private `histogram` helper, but without its
/// `T: Ord` bound (signed arcsec values can't implement `Ord` due to
/// `NaN`, so `AggStat<f64>` isn't usable here).
/// Bucket a raw `f64` sample into a [`Histogram`] using **robust**
/// (percentile) bounds rather than raw min/max — a handful of degenerate/
/// divergent outliers (this dataset has along-track values up to
/// ±647000″) would otherwise stretch the bin range so far that every bin
/// near the actual median collapses into one giant bar, hiding the shape
/// of the typical-case distribution entirely. Values outside
/// `[lo_percentile, hi_percentile]` are clipped into the first/last bin
/// (every sample is still counted, just resolution is spent where the
/// bulk of the data actually is).
fn histogram_f64(
    sample: &[f64],
    n_bins: usize,
    lo_percentile: f64,
    hi_percentile: f64,
) -> Histogram {
    let mut sorted: Vec<f64> = sample.to_vec();
    sorted.sort_by(f64::total_cmp);
    let percentile = |p: f64| -> f64 {
        let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let lo = percentile(lo_percentile);
    let hi = percentile(hi_percentile);

    let width = (hi - lo) / n_bins as f64;
    let edges: Vec<f64> = (0..=n_bins).map(|i| lo + width * i as f64).collect();
    let mut counts = vec![0usize; n_bins];
    if width == 0.0 || !width.is_finite() {
        counts[0] = sample.len();
        return Histogram { edges, counts };
    }
    for &x in sample {
        let idx = (((x - lo) / width) as usize).clamp(0, n_bins - 1);
        counts[idx] += 1;
    }
    Histogram { edges, counts }
}

/// Deep-dive on `SearchedButNotMatched` cases whose last real update was
/// less than [`SHORT_DT_THRESHOLD_DAYS`] ago — the regime where the
/// confirmed n-body secular-drift mechanism cannot be the (whole)
/// explanation, so this breaks the along-track bias down along every axis
/// already instrumented to let the data point at whatever else is going
/// on, rather than presupposing an answer.
fn print_short_dt_not_matched_diagnostics(
    stats: &[TrajStat],
    traj_population: &AHashMap<TrajId, Population>,
) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!(
        "[Global] SearchedButNotMatched, dt_since_last_real_update < {SHORT_DT_THRESHOLD_DAYS:.0}d \
         — short-dt regime investigation"
    );
    println!("{sep}");

    struct Row<'a> {
        outcome: &'a ObsOutcome,
        traj_id: &'a TrajId,
    }
    let rows: Vec<Row> = stats
        .iter()
        .flat_map(|s| {
            s.outcomes.iter().map(move |o| Row {
                outcome: o,
                traj_id: &s.traj_id,
            })
        })
        .filter(|r| r.outcome.reason == MissReason::SearchedButNotMatched)
        .filter(|r| r.outcome.dt_since_last_real_update < SHORT_DT_THRESHOLD_DAYS)
        .collect();

    println!("  n = {}", rows.len());
    if rows.is_empty() {
        println!("  (none)");
        println!("{sep}");
        return;
    }

    let along: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.outcome.along_track_arcsec)
        .collect();
    let cross: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.outcome.cross_track_arcsec)
        .collect();
    if !along.is_empty() {
        print_metric_row("Along-track (\", signed)", &metric_stats(&along, |v| *v));
    }
    if !cross.is_empty() {
        print_metric_row("Cross-track (\", signed)", &metric_stats(&cross, |v| *v));
    }
    if !along.is_empty() {
        println!("\n  Along-track error histogram (signed, arcsec) — sign consistency check:");
        print!("{}", histogram_f64(&along, 40, 1.0, 99.0));
    }

    println!("\n  -- By arc span since bootstrap (total two-body arc length) --");
    for (label, lo, hi) in [
        ("<7d", 0.0, 7.0),
        ("7-30d", 7.0, 30.0),
        ("30-90d", 30.0, 90.0),
        ("90d+", 90.0, f64::INFINITY),
    ] {
        let subset: Vec<f64> = rows
            .iter()
            .filter(|r| {
                r.outcome.arc_span_since_bootstrap_days >= lo
                    && r.outcome.arc_span_since_bootstrap_days < hi
            })
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        if subset.is_empty() {
            continue;
        }
        println!(
            "    {label:<8} n={:<8} {}",
            subset.len(),
            fmt_stats(&metric_stats(&subset, |v| *v))
        );
    }

    println!("\n  -- By real updates consumed so far --");
    for (label, lo, hi) in [
        ("1-5", 1usize, 5usize),
        ("6-15", 6, 15),
        ("16-30", 16, 30),
        ("31+", 31, usize::MAX),
    ] {
        let subset: Vec<f64> = rows
            .iter()
            .filter(|r| {
                r.outcome.n_real_updates_so_far >= lo && r.outcome.n_real_updates_so_far <= hi
            })
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        if subset.is_empty() {
            continue;
        }
        println!(
            "    {label:<8} n={:<8} {}",
            subset.len(),
            fmt_stats(&metric_stats(&subset, |v| *v))
        );
    }

    println!("\n  -- By orbital-class population --");
    for population in Population::all() {
        let subset: Vec<f64> = rows
            .iter()
            .filter(|r| {
                traj_population
                    .get(r.traj_id)
                    .copied()
                    .unwrap_or(Population::Unknown)
                    == population
            })
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        if subset.is_empty() {
            continue;
        }
        println!(
            "    {:<24} n={:<8} {}",
            population.label(),
            subset.len(),
            fmt_stats(&metric_stats(&subset, |v| *v))
        );
    }

    println!("\n  -- By filter confidence --");
    let is_confident = is_confident_outcome;
    let confident: Vec<f64> = rows
        .iter()
        .filter(|r| is_confident(r.outcome))
        .filter_map(|r| r.outcome.along_track_arcsec)
        .collect();
    let unconverged: Vec<f64> = rows
        .iter()
        .filter(|r| !is_confident(r.outcome))
        .filter_map(|r| r.outcome.along_track_arcsec)
        .collect();
    if !confident.is_empty() {
        println!(
            "    confident   n={:<8} {}",
            confident.len(),
            fmt_stats(&metric_stats(&confident, |v| *v))
        );
    }
    if !unconverged.is_empty() {
        println!(
            "    unconverged n={:<8} {}",
            unconverged.len(),
            fmt_stats(&metric_stats(&unconverged, |v| *v))
        );
    }

    let nis: Vec<f64> = rows.iter().filter_map(|r| r.outcome.nis).collect();
    if !nis.is_empty() {
        print_metric_row("\n  Predictive NIS", &metric_stats(&nis, |v| *v));
    }
    let ratio: Vec<f64> = rows
        .iter()
        .filter_map(
            |r| match (r.outcome.separation_arcsec, r.outcome.region_radius_arcsec) {
                (Some(s), Some(rad)) if rad > 0.0 => Some(s / rad),
                _ => None,
            },
        )
        .collect();
    if !ratio.is_empty() {
        print_metric_row(
            "  Separation / region radius",
            &metric_stats(&ratio, |v| *v),
        );
    }

    println!("{sep}");
}

/// Deep-dive on `SearchedButNotMatched` cases at the first ("step 1") and
/// second ("step 2") observation after the seed arc — where the tracking
/// takes over from the seeding's Gauss orbit. Distinguishes a residual
/// error of the seed orbit (along-track dominated, fading after a few
/// updates) from a systematic effect that persists.
fn print_bootstrap_residual_diagnostics(
    stats: &[TrajStat],
    traj_population: &AHashMap<TrajId, Population>,
) {
    struct Row<'a> {
        outcome: &'a ObsOutcome,
        traj_id: &'a TrajId,
        /// Position within the trajectory's own `outcomes` (0-based —
        /// `step` label `i+1`, same convention as
        /// `print_miss_reason_by_step`). **Not** the same thing as
        /// `outcome.n_real_updates_so_far`: `Branch::from_seed_orbit`
        /// counts the seed arc's detections as real updates, and that field
        /// only advances on an actual "Found", so a missed step 1 leaves
        /// step 2 at the same count. Position in the sequence is the only
        /// reliable way to isolate "the Nth observation after the seed
        /// arc".
        step_index: usize,
    }

    fn print_breakdown(label: &str, rows: &[&Row], traj_population: &AHashMap<TrajId, Population>) {
        println!("\n  ── {label} ──");
        println!("    n = {}", rows.len());
        if rows.is_empty() {
            println!("    (none)");
            return;
        }

        let along: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        let cross: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.outcome.cross_track_arcsec)
            .collect();
        if !along.is_empty() {
            print_metric_row(
                "    Along-track (\", signed)",
                &metric_stats(&along, |v| *v),
            );
        }
        if !cross.is_empty() {
            print_metric_row(
                "    Cross-track (\", signed)",
                &metric_stats(&cross, |v| *v),
            );
        }
        if !along.is_empty() {
            println!("\n    Along-track error histogram (signed, arcsec):");
            print!("{}", histogram_f64(&along, 30, 1.0, 99.0));
        }

        println!("\n    -- By orbital-class population --");
        for population in Population::all() {
            let subset: Vec<f64> = rows
                .iter()
                .filter(|r| {
                    traj_population
                        .get(r.traj_id)
                        .copied()
                        .unwrap_or(Population::Unknown)
                        == population
                })
                .filter_map(|r| r.outcome.along_track_arcsec)
                .collect();
            if subset.is_empty() {
                continue;
            }
            println!(
                "      {:<24} n={:<8} {}",
                population.label(),
                subset.len(),
                fmt_stats(&metric_stats(&subset, |v| *v))
            );
        }

        println!("\n    -- By filter confidence --");
        let is_confident = is_confident_outcome;
        let confident: Vec<f64> = rows
            .iter()
            .filter(|r| is_confident(r.outcome))
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        let unconverged: Vec<f64> = rows
            .iter()
            .filter(|r| !is_confident(r.outcome))
            .filter_map(|r| r.outcome.along_track_arcsec)
            .collect();
        if !confident.is_empty() {
            println!(
                "      confident   n={:<8} {}",
                confident.len(),
                fmt_stats(&metric_stats(&confident, |v| *v))
            );
        }
        if !unconverged.is_empty() {
            println!(
                "      unconverged n={:<8} {}",
                unconverged.len(),
                fmt_stats(&metric_stats(&unconverged, |v| *v))
            );
        }

        let dt: Vec<f64> = rows
            .iter()
            .map(|r| r.outcome.dt_since_last_real_update)
            .filter(|v| v.is_finite())
            .collect();
        if !dt.is_empty() {
            print_metric_row(
                "    Days since last real update",
                &metric_stats(&dt, |v| *v),
            );
        }
        let arc_span: Vec<f64> = rows
            .iter()
            .map(|r| r.outcome.arc_span_since_bootstrap_days)
            .filter(|v| v.is_finite())
            .collect();
        if !arc_span.is_empty() {
            print_metric_row(
                "    Arc span since bootstrap (days)",
                &metric_stats(&arc_span, |v| *v),
            );
        }
        let nis: Vec<f64> = rows.iter().filter_map(|r| r.outcome.nis).collect();
        if !nis.is_empty() {
            print_metric_row("    Predictive NIS", &metric_stats(&nis, |v| *v));
        }
        let ratio: Vec<f64> = rows
            .iter()
            .filter_map(
                |r| match (r.outcome.separation_arcsec, r.outcome.region_radius_arcsec) {
                    (Some(s), Some(rad)) if rad > 0.0 => Some(s / rad),
                    _ => None,
                },
            )
            .collect();
        if !ratio.is_empty() {
            print_metric_row(
                "    Separation / region radius",
                &metric_stats(&ratio, |v| *v),
            );
        }
    }

    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] SearchedButNotMatched — bootstrap residual (step 1 / step 2)");
    println!("{sep}");

    let all_rows: Vec<Row> = stats
        .iter()
        .flat_map(|s| {
            s.outcomes
                .iter()
                .enumerate()
                .map(move |(step_index, o)| Row {
                    outcome: o,
                    traj_id: &s.traj_id,
                    step_index,
                })
        })
        .filter(|r| r.outcome.reason == MissReason::SearchedButNotMatched)
        .collect();

    let step1: Vec<&Row> = all_rows.iter().filter(|r| r.step_index == 0).collect();
    let step2: Vec<&Row> = all_rows.iter().filter(|r| r.step_index == 1).collect();

    print_breakdown(
        "step 1 (first observation after the seed arc)",
        &step1,
        traj_population,
    );
    print_breakdown(
        "step 2 (second observation after the seed arc)",
        &step2,
        traj_population,
    );
    println!("{sep}");
}

fn print_mot_global_stats(stats: &[TrajStat]) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!(
        "[Global] MOT candidate contamination over {} trackable trajectories",
        stats.len()
    );
    println!("{sep}");

    let total_visits: usize = stats.iter().map(TrajStat::n_visits).sum();
    let total_visits_with_true: usize = stats.iter().map(TrajStat::n_visits_with_true).sum();
    let total_candidates: u64 = stats.iter().map(TrajStat::total_candidates).sum();
    let total_bad: u64 = stats.iter().map(TrajStat::total_bad).sum();

    println!("  Visits examined                       : {total_visits}");
    println!(
        "  Visits containing the true observation : {total_visits_with_true} ({:.1}%)",
        100.0 * total_visits_with_true as f64 / total_visits.max(1) as f64
    );
    println!("  Candidates found in error boxes        : {total_candidates}");
    println!(
        "  Bad candidates (non-true)              : {total_bad} ({:.1}% of all candidates)",
        100.0 * total_bad as f64 / total_candidates.max(1) as f64
    );

    println!("{sep}");
    print_metric_row(
        "Coverage (%) per trajectory",
        &metric_stats(stats, |s| s.coverage as f64),
    );
    print_metric_row(
        "Mean bad candidates / visit (per traj)",
        &metric_stats(stats, TrajStat::mean_bad_per_visit),
    );
    print_metric_row(
        "Bad candidate rate (%) (per traj)",
        &metric_stats(stats, TrajStat::bad_candidate_rate_pct),
    );

    let mut n_cand_with_true: Vec<u32> = Vec::new();
    let mut n_cand_without_true: Vec<u32> = Vec::new();
    for s in stats {
        for v in &s.visit_stat {
            if v.true_in_visit {
                n_cand_with_true.push(v.n_candidates);
            } else {
                n_cand_without_true.push(v.n_candidates);
            }
        }
    }

    println!("\n[Global] Candidates per visit — visits WITH the true observation");
    if n_cand_with_true.is_empty() {
        println!("  (none)");
    } else {
        print!("{}", AggStat::from_sample(&n_cand_with_true, Some(20)));
    }

    println!("\n[Global] Candidates per visit — visits WITHOUT the true observation");
    if n_cand_without_true.is_empty() {
        println!("  (none)");
    } else {
        print!("{}", AggStat::from_sample(&n_cand_without_true, Some(20)));
    }

    // ── Same histograms after the default filter cascade ────────────────
    let mut n_cascade_with_true: Vec<u32> = Vec::new();
    let mut n_cascade_without_true: Vec<u32> = Vec::new();
    let mut n_true_lost_visits = 0usize;
    let mut total_candidates_cascade = 0u64;
    let mut total_bad_cascade = 0u64;
    let mut max_candidates_cascade = 0u32;
    for s in stats {
        for v in &s.visit_stat {
            total_candidates_cascade += v.n_candidates_cascade as u64;
            total_bad_cascade += v.n_bad_cascade as u64;
            max_candidates_cascade = max_candidates_cascade.max(v.n_candidates_cascade);
            if v.true_in_visit {
                n_cascade_with_true.push(v.n_candidates_cascade);
                if !v.true_in_visit_cascade {
                    n_true_lost_visits += 1;
                }
            } else {
                n_cascade_without_true.push(v.n_candidates_cascade);
            }
        }
    }

    println!("\n[Global] AFTER default cascade — summary");
    println!("  Candidates surviving the cascade       : {total_candidates_cascade}");
    println!(
        "  Bad candidates surviving               : {total_bad_cascade} ({:.1}% of survivors)",
        100.0 * total_bad_cascade as f64 / total_candidates_cascade.max(1) as f64
    );
    println!("  Max candidates in a single visit AFTER cascade : {max_candidates_cascade}");
    println!(
        "  ⚠️  Visits where the TRUE obs was removed : {n_true_lost_visits} (recall loss — must be ~0)"
    );

    println!("\n[Global] AFTER cascade — candidates per visit, visits WITH the true observation");
    if n_cascade_with_true.is_empty() {
        println!("  (none)");
    } else {
        print!("{}", AggStat::from_sample(&n_cascade_with_true, Some(20)));
    }

    println!(
        "\n[Global] AFTER cascade — candidates per visit, visits WITHOUT the true observation"
    );
    if n_cascade_without_true.is_empty() {
        println!("  (none)");
    } else {
        print!(
            "{}",
            AggStat::from_sample(&n_cascade_without_true, Some(20))
        );
    }
}

/// Dataset-wide shadow table of every candidate filter (plus the default
/// cascade), and the per-population breakdown of `removed_true` — the recall
/// guard, overall and per orbital class so exotic populations aren't
/// silently sacrificed to MBA-driven aggregates.
fn print_candidate_filter_diagnostics(
    stats: &[TrajStat],
    suite: &[Box<dyn CandidateFilter>],
    traj_population: &AHashMap<TrajId, Population>,
) {
    let sep = "=".repeat(90);
    println!("\n{sep}");
    println!("[Global] Candidate-filter shadow study (each filter sees the same raw candidates)");
    println!("{sep}");

    let mut merged = ShadowStats::new(suite.len());
    for s in stats {
        merged.absorb(&s.shadow);
    }

    let total_candidates: u64 = stats.iter().map(TrajStat::total_candidates).sum();
    let total_bad: u64 = stats.iter().map(TrajStat::total_bad).sum();
    let total_true = total_candidates - total_bad;

    println!(
        "  {:<22} {:>10} {:>9} {:>12} {:>13} {:>13} {:>11}",
        "Filter", "cand_in", "removed", "removed_bad", "removed_TRUE", "bad_removed%", "true_lost%"
    );
    let print_row = |name: &str, c: &fink_fat_eval::candidate_filters::FilterCounters| {
        println!(
            "  {:<22} {:>10} {:>9} {:>12} {:>13} {:>12.2} {:>10.4}",
            name,
            c.cand_in,
            c.removed,
            c.removed_bad,
            c.removed_true,
            100.0 * c.removed_bad as f64 / total_bad.max(1) as f64,
            100.0 * c.removed_true as f64 / total_true.max(1) as f64,
        );
    };
    for (filter, counters) in suite.iter().zip(&merged.per_filter) {
        print_row(&filter.name(), counters);
    }
    let cascade_names: Vec<String> = DEFAULT_CASCADE
        .iter()
        .filter_map(|&i| suite.get(i).map(|f| f.name()))
        .collect();
    print_row("CASCADE", &merged.cascade);
    println!("  (cascade = {})", cascade_names.join(" ∧ "));

    // removed_TRUE per orbital-class population — only for filters that
    // actually removed true observations somewhere.
    let populations = Population::all();
    println!("\n  removed_TRUE by population (filters with removed_TRUE > 0 only):");
    println!(
        "  {:<22} {}",
        "Filter",
        populations
            .iter()
            .map(|p| format!("{:>12}", p.label().split('/').next().unwrap_or(p.label())))
            .collect::<String>()
    );
    let mut any_row = false;
    for (fi, filter) in suite.iter().enumerate() {
        if merged.per_filter[fi].removed_true == 0 {
            continue;
        }
        any_row = true;
        let mut per_pop = [0u64; 7];
        for s in stats {
            let removed_true = s.shadow.per_filter.get(fi).map_or(0, |c| c.removed_true);
            if removed_true == 0 {
                continue;
            }
            let population = traj_population
                .get(&s.traj_id)
                .copied()
                .unwrap_or(Population::Unknown);
            let slot = populations
                .iter()
                .position(|p| *p == population)
                .unwrap_or(6);
            per_pop[slot] += removed_true;
        }
        println!(
            "  {:<22} {}",
            filter.name(),
            per_pop
                .iter()
                .map(|n| format!("{n:>12}"))
                .collect::<String>()
        );
    }
    if !any_row {
        println!("  (no filter removed any true observation)");
    }
    println!("{sep}");
}

/// Rank trajectories by mean bad-candidates-per-visit (descending) and
/// return the `n` worst — trajectories with zero visits are excluded (no
/// contamination signal to rank on).
fn select_worst_by_bad_rate(stats: &[TrajStat], n: usize) -> Vec<&TrajStat> {
    let mut ranked: Vec<&TrajStat> = stats.iter().filter(|s| s.n_visits() > 0).collect();
    ranked.sort_by(|a, b| {
        b.mean_bad_per_visit()
            .partial_cmp(&a.mean_bad_per_visit())
            .unwrap_or(Ordering::Equal)
    });
    ranked.into_iter().take(n).collect()
}

fn print_worst_trajectories_table(items: &[&TrajStat]) {
    println!("\n--- ⚠️  Worst trajectories (highest mean bad candidates / visit) ---");
    if items.is_empty() {
        println!("  (none)");
        return;
    }
    println!(
        "{:>12}  {:>6}  {:>7}  {:>8}  {:>7}  {:>7}  {:>10}  {:>9}  {:>7}",
        "traj_id",
        "n_obs",
        "n_visit",
        "n_v_true",
        "n_cand",
        "n_bad",
        "bad/visit",
        "bad_rate%",
        "cov%"
    );
    for s in items {
        println!(
            "{:>12}  {:>6}  {:>7}  {:>8}  {:>7}  {:>7}  {:>10.3}  {:>9.1}  {:>7.1}",
            s.traj_id,
            s.n_obs_total,
            s.n_visits(),
            s.n_visits_with_true(),
            s.total_candidates(),
            s.total_bad(),
            s.mean_bad_per_visit(),
            s.bad_candidate_rate_pct(),
            s.coverage,
        );
    }
}

fn print_worst_trajectory_detail(s: &TrajStat) {
    println!(
        "\n### Trajectory {} — per-visit detail ({} visits, {} true obs added / {}) ###",
        s.traj_id,
        s.n_visits(),
        s.n_true_obs_added,
        s.n_obs_true
    );
    println!(
        "  {:>10}  {:>6}  {:>9}  {:>8}  {:>6}",
        "night", "visit", "true_obs?", "n_cand", "n_bad"
    );
    for v in &s.visit_stat {
        println!(
            "  {:>10}  {:>6}  {:>9}  {:>8}  {:>6}",
            v.night_id,
            v.visit_index,
            if v.true_in_visit { "YES" } else { "NO" },
            v.n_candidates,
            v.n_bad,
        );
    }
}

// ── Entry point ────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("FINKFAT_LOG")
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(true)
        .without_time()
        .with_ansi(false)
        .init();

    let cli = Cli::parse();

    let fink_fat_eval::cli::EvalInputs {
        engine_config,
        dataset: obs_dataset,
    } = cli.load_inputs()?;
    let kalman_ctx =
        fink_fat_io::ephem::build_kalman_context(&engine_config.kalman_shared_context)?;
    let seeding_context = fink_fat_io::seeding::context(&engine_config.seeding)?;

    println!(
        "Scanning the dataset and running the MOT candidate-contamination study on every trackable trajectory…"
    );

    let (stats, counters) = process_all_trajectories_mot(
        &obs_dataset,
        &engine_config,
        &kalman_ctx,
        &engine_config.lineage_filter,
        &seeding_context,
    );

    print_mot_run_counters(&counters, stats.len());

    if stats.is_empty() {
        println!("\nNo trajectory produced a usable MOT result.");
        return Ok(());
    }

    print_mot_global_stats(&stats);
    print_miss_reason_histogram(&stats);
    print_truncation_reason_histogram(&stats);
    write_failure_dumps(&stats);
    print_miss_reason_by_step(&stats);
    print_geometry_diagnostics_by_reason(&stats);
    print_nis_calibration(&stats);

    let traj_population = match &cli.ground_truth {
        Some(gt_path) => fink_fat_eval::population::load_traj_populations(gt_path)?,
        None => AHashMap::default(),
    };
    print_candidate_filter_diagnostics(&stats, &default_filter_suite(), &traj_population);
    print_along_track_bias_by_population(&stats, &traj_population);
    print_short_dt_not_matched_diagnostics(&stats, &traj_population);
    print_bootstrap_residual_diagnostics(&stats, &traj_population);
    write_short_dt_case_dumps(&stats);
    write_bootstrap_step_dumps(&stats);

    let worst = select_worst_by_bad_rate(&stats, N_WORST);
    print_worst_trajectories_table(&worst);
    for s in &worst {
        print_worst_trajectory_detail(s);
    }

    Ok(())
}
