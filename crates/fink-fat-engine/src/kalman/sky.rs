//! Numerics of 2 × 2 sky covariances and of Gaussians on the sky.
//!
//! The filter measures two angles: every statistical decision (gate,
//! likelihood, gain) goes through a 2 × 2 covariance `S`. This module holds
//! the few operations on them, written once:
//!
//! * [`wrap_angle`] folds a right-ascension residual across `0 / 2π`;
//! * [`regularize_covariance_2x2`] makes a round-off-damaged `S` safely
//!   positive definite, and [`try_invert_2x2`] inverts it in closed form;
//! * [`largest_eigenvalue_2x2`] gives the semi-major axis of an ellipse;
//! * [`SkyGaussian`] is a predicted sky position `N(μ, S)`, with `S⁻¹` and
//!   the normalization cached for repeated tests.

use std::f64::consts::PI;

use nalgebra::Matrix2;

/// Wrap an angle to the interval $(-\pi, \pi]$.
///
/// Used to fold the right-ascension component of the innovation across the
/// $0 / 2\pi$ discontinuity so that, e.g., an observed RA of $0.01$ rad and a
/// predicted RA of $6.27$ rad produce a small residual rather than a $\sim 2\pi$
/// one.
#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    let wrapped = angle.rem_euclid(2.0 * PI);
    if wrapped > PI {
        wrapped - 2.0 * PI
    } else {
        wrapped
    }
}

/// Relative jitter step for [`regularize_covariance_2x2`], as a fraction of
/// the matrix's trace, applied per escalation round.
const SKY_COVARIANCE_JITTER_RATIO: f64 = 1e-6;

/// Absolute jitter floor (rad²) for [`regularize_covariance_2x2`], used when
/// the trace itself is at/near zero (so a purely relative jitter would be
/// zero too). Utterly negligible physically (≪ 1 µas²) — only there so the
/// jitter is never exactly zero.
const SKY_COVARIANCE_JITTER_ABS: f64 = 1e-20;

/// Smallest `det(S)` (rad⁴) [`regularize_covariance_2x2`] lets through: a
/// floor on the innovation covariance, `σ ≈ 2″` per axis.
///
/// Not a numerical safeguard — [`MIN_RELATIVE_DET_RATIO`] is — but a model
/// term: below it, `S` is inflated (by the jitter escalation, so in steps of
/// up to ×10) until `det(S)` reaches it, and the gate, the likelihood and
/// the Kalman gain all see a sky uncertainty of at least ~2″. It covers what
/// the two-body model leaves out (aberration, perturbations): measured on
/// the smoke benchmark, a purely relative floor (the filter trusting its own
/// sub-arcsecond `S`) multiplied the foreign detections of the kept
/// lineages by 4.5 and lowered their purity from 99.01 % to 98.83 %.
pub(crate) const MIN_INNOVATION_DETERMINANT: f64 = 1e-20;

/// How confidently positive `det(S)` must be, relative to `trace(S)²`,
/// before [`regularize_covariance_2x2`] considers a candidate matrix "safe"
/// — i.e. safely above the floating-point round-off floor of the direct
/// `a·d - b·b` computation any consumer ([`KalmanFilter::update`](super::KalmanFilter::update), the
/// lineage filter's gate) will redo independently.
const MIN_RELATIVE_DET_RATIO: f64 = 1e-12;

/// Escalation rounds [`regularize_covariance_2x2`] allows before giving up
/// and returning its best attempt — in practice 1-2 rounds always suffice
/// (each multiplies the jitter's effect roughly geometrically relative to
/// the fixed target ratio), this is just a hard safety bound.
const MAX_REGULARIZE_ROUNDS: u32 = 8;

/// Symmetrize a 2×2 sky covariance and, if needed, nudge it towards a
/// comfortably positive-definite matrix — verified by directly
/// recomputing the determinant the same way a consumer will, rather than
/// trusting a one-shot eigenvalue calculation.
///
/// # Why this exists
///
/// `S = H·P·Hᵀ + R` (the innovation covariance used for gating, the
/// predictive log-likelihood, and the Kalman gain) is, mathematically,
/// always symmetric positive semi-definite. But `H` is a pure row-selector
/// (see [`OBSERVATION_JACOBIAN`](super::update::OBSERVATION_JACOBIAN)), so `H·P·Hᵀ` is literally the top-left 2×2
/// block of the 6×6 state covariance `P` — and nothing in this crate's
/// predict/update path (`propagate_covariance`, [`KalmanFilter::update`](super::KalmanFilter::update)) ever
/// symmetrizes `P` or floors its
/// eigenvalues. After enough real updates (observed in production after
/// ~10-20+), `P` can shrink to a magnitude comparable to `f64` round-off, or
/// become extremely ill-conditioned (RA/Dec correlation near ±1), at which
/// point the extracted 2×2 block can come out **not even symmetric**, with
/// a **negative** diagonal entry, or with a determinant that flickers
/// across zero depending on which formula recomputes it — impossible for a
/// true covariance, and fatal downstream: the gate and `nalgebra`'s
/// `try_inverse()` both require a genuinely positive-definite `S`, so an
/// unregularized `S` gates the whole lineage out over what is actually just
/// floating-point noise, not a real statistical inconsistency.
///
/// An earlier version of this function computed the eigenvalues once via
/// `mid ± sqrt(half_diff² + b²)` and shifted analytically to a target
/// floor. That is exact in real arithmetic, but for the most
/// ill-conditioned observed cases (`mid` and `delta` both ~1e8-1e9 while
/// the true `lambda_min` is a few hundred) computing `lambda_min = mid -
/// delta` is itself a catastrophic-cancellation subtraction — on exactly
/// the class of matrix this function targets. Worse, even a mathematically
/// correct shift could still read back as non-positive once the *consumer*
/// (the gate, `try_inverse()`) independently recomputes
/// the determinant its own way. This version instead escalates a
/// trace-proportional jitter and **directly checks the same `a·d - b·b`
/// formula the consumers use** after each round, so the guarantee is
/// empirical, not just analytical.
///
/// It is applied once, where `S = H·P·Hᵀ + R` is built
/// ([`Innovation`](super::Innovation)), so the gate and the update see the
/// same `S`.
///
/// It also floors `det(S)` at `MIN_INNOVATION_DETERMINANT` = `1e-20` rad⁴ (`σ ≈ 2″`
/// per axis), a deliberate model term: below it, `S` is inflated, so the
/// gate, the likelihood and the gain never see a sky uncertainty under ~2″
/// (measured: removing it costs purity).
///
/// # What it does *not* do
///
/// It does not touch `P` itself — only the 2×2 `S` derived from it, at the
/// point it's about to be used for a statistical decision. `P` can still
/// carry the same tiny asymmetry into the next propagate/update step; this
/// is a targeted fix for the reported failure mode, not a general
/// numerical overhaul of the covariance pipeline.
pub fn regularize_covariance_2x2(s: Matrix2<f64>) -> Matrix2<f64> {
    let sym = (s + s.transpose()) * 0.5;

    let a0 = sym[(0, 0)];
    let b0 = sym[(0, 1)];
    let d0 = sym[(1, 1)];

    // Closed-form eigenvalues of the symmetrized input — a *guide* for how
    // much to shift, not the final word: for the most ill-conditioned
    // inputs this `mid - delta` subtraction can itself lose precision (see
    // this function's doc), so any decision it informs is always verified
    // below by directly recomputing the determinant, and escalated
    // geometrically (not just once) if the guide undershot.
    let mid = (a0 + d0) / 2.0;
    let half_diff = (a0 - d0) / 2.0;
    let delta = (half_diff * half_diff + b0 * b0).sqrt();
    let lambda_min_guide = mid - delta;
    let lambda_max_guide = (mid + delta).abs();

    let scale = lambda_max_guide
        .max(a0.abs())
        .max(d0.abs())
        .max(SKY_COVARIANCE_JITTER_ABS);
    let min_det = (scale * scale * MIN_RELATIVE_DET_RATIO).max(MIN_INNOVATION_DETERMINANT);

    // Fast path: already comfortably positive-definite by direct
    // recomputation — leave it untouched (no perturbation of an
    // already-sane covariance, and trivially idempotent).
    let det0 = a0 * d0 - b0 * b0;
    if det0 >= min_det && a0 > 0.0 && d0 > 0.0 {
        return sym;
    }

    // Initial guess: enough to bring the (possibly imprecise) `lambda_min`
    // estimate up to a small positive target.
    let target_floor = scale * SKY_COVARIANCE_JITTER_RATIO;
    let mut jitter = (target_floor - lambda_min_guide).max(target_floor);

    for _ in 0..MAX_REGULARIZE_ROUNDS {
        let candidate = sym + Matrix2::identity() * jitter;
        let a = candidate[(0, 0)];
        let b = candidate[(0, 1)];
        let d = candidate[(1, 1)];
        let det = a * d - b * b;

        if det >= min_det && a > 0.0 && d > 0.0 {
            return candidate;
        }

        // The guide undershot (extreme condition number, or its own
        // cancellation error) — escalate geometrically rather than
        // creeping up by a fixed small step, so this converges in a
        // handful of rounds regardless of how far off the guide was.
        jitter = (jitter * 10.0).max(target_floor);
    }

    sym + Matrix2::identity() * jitter
}

/// Closed-form inverse of a 2×2 matrix — exact, no internal
/// invertibility heuristic (unlike `nalgebra`'s generic `try_inverse()`,
/// which rejected some [`regularize_covariance_2x2`]-regularized matrices
/// whose determinant is, in fact, comfortably positive by direct
/// computation — see that function's doc). Only meant to be called on a
/// matrix already known to be safely positive-definite (i.e. straight
/// after [`regularize_covariance_2x2`]); returns `None` only for a
/// genuinely non-positive or non-finite determinant, as a last-resort
/// safety net.
pub fn try_invert_2x2(s: &Matrix2<f64>) -> Option<Matrix2<f64>> {
    let a = s[(0, 0)];
    let b = s[(0, 1)];
    let c = s[(1, 0)];
    let d = s[(1, 1)];
    let det = a * d - b * c;
    if !det.is_finite() || det <= 0.0 {
        return None;
    }
    Some(Matrix2::new(d, -b, -c, a) / det)
}

/// A Gaussian on the sky: the predicted position of a detection,
/// `N(μ, S)` with `μ = (center_ra, center_dec)`.
///
/// `S⁻¹` and the normalization constant are computed once at construction,
/// since they are reused for every candidate tested against the Gaussian.
#[derive(Debug, Clone)]
pub struct SkyGaussian {
    /// Mean right ascension `μ_RA`, rad.
    pub center_ra: f64,
    /// Mean declination `μ_Dec`, rad.
    pub center_dec: f64,
    /// Covariance `S` of `(RA, Dec)`, rad².
    pub s: Matrix2<f64>,
    /// Cached `S⁻¹`.
    s_inv: Matrix2<f64>,
    /// Cached `1 / (2π √|S|)`.
    norm_const: f64,
}

impl SkyGaussian {
    /// The Gaussian of mean `(center_ra, center_dec)` (rad) and covariance
    /// `s` (rad²).
    ///
    /// `None` when `s` is not positive definite (determinant `≤ 0`, or not
    /// invertible).
    pub fn new(center_ra: f64, center_dec: f64, s: Matrix2<f64>) -> Option<Self> {
        let det = s.determinant();
        if det <= 0.0 {
            return None;
        }
        let s_inv = s.try_inverse()?;
        Some(Self {
            center_ra,
            center_dec,
            s,
            s_inv,
            norm_const: 1.0 / (std::f64::consts::TAU * det.sqrt()),
        })
    }

    /// Squared Mahalanobis distance `(z − μ)ᵀ S⁻¹ (z − μ)` of the sky
    /// position `z = (ra, dec)` (rad), RA difference wrapped into
    /// `(−π, π]`.
    pub fn mahalanobis2(&self, ra: f64, dec: f64) -> f64 {
        let nu = nalgebra::Vector2::new(wrap_angle(ra - self.center_ra), dec - self.center_dec);
        (nu.transpose() * self.s_inv * nu)[(0, 0)]
    }

    /// Whether `(ra, dec)` (rad) is inside the `chi2` ellipse
    /// (squared Mahalanobis distance `≤ chi2`).
    pub fn contains(&self, ra: f64, dec: f64, chi2: f64) -> bool {
        self.mahalanobis2(ra, dec) <= chi2
    }

    /// Density `N(z; μ, S)` at `z = (ra, dec)` (rad), in rad⁻².
    pub fn density(&self, ra: f64, dec: f64) -> f64 {
        self.norm_const * (-0.5 * self.mahalanobis2(ra, dec)).exp()
    }
}

/// Largest eigenvalue of a symmetric 2 × 2 matrix, analytically: for
/// `S = [[a, b], [b, d]]`, `λ_max = (a + d)/2 + √(((a − d)/2)² + b²)`.
pub fn largest_eigenvalue_2x2(s: &Matrix2<f64>) -> f64 {
    let a = s[(0, 0)];
    let d = s[(1, 1)];
    let b = s[(0, 1)];
    let mid = (a + d) / 2.0;
    let half_diff = (a - d) / 2.0;
    mid + (half_diff * half_diff + b * b).sqrt()
}

#[cfg(test)]
mod regularize_covariance_2x2_tests {
    use super::*;

    /// Independent (not reusing production code) closed-form eigenvalues of
    /// a symmetric 2x2 matrix `[[a, b], [b, d]]`, returned as `(min, max)`.
    /// Used to check properties of `regularize_covariance_2x2`'s output
    /// without the test being circular with its implementation.
    fn eigenvalues_2x2_symmetric(a: f64, b: f64, d: f64) -> (f64, f64) {
        let mid = (a + d) / 2.0;
        let half_diff = (a - d) / 2.0;
        let delta = (half_diff * half_diff + b * b).sqrt();
        (mid - delta, mid + delta)
    }

    // ── Literal regression cases ────────────────────────────────────────
    //
    // Exact innovation-covariance matrices dumped by `fink-fat-eval`'s
    // `mot_analysis` binary (see `MissReason::SearchedButNotMatched`/
    // `TruncationReason::CollapsedByPropagation` in `mot_analysis.rs`) and
    // replayed through the filter's update — all had `determinant() <= 0.0`,
    // collapsing the whole lineage over pure
    // floating-point round-off rather than a real statistical
    // inconsistency. See `regularize_covariance_2x2`'s doc for the root
    // cause (no symmetrization anywhere in the covariance pipeline).

    #[test]
    fn regression_traj_82383_night_2955_step_2() {
        let s = Matrix2::new(
            -7.126610055882935e-14,
            -1.8155220016834643e-15,
            5.121044093039917e-16,
            1.072809572322692e-12,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_64143_night_2955_step_2() {
        let s = Matrix2::new(
            -1.2837237265074153e-11,
            8.155722712507546e-13,
            -1.9861222820417394e-12,
            1.3103678935782051e-12,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_12756_night_2954_step_23() {
        let s = Matrix2::new(
            -3.655307480843675e-12,
            -4.2840896689616284e-14,
            1.6525853102593324e-13,
            1.0344038646552826e-12,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_17452_night_3107_step_20() {
        let s = Matrix2::new(
            5.0386418790012124e-6,
            -1.7424781242966344e-6,
            -1.7448758172496e-6,
            5.981091795729314e-7,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn well_conditioned_covariance_is_unchanged() {
        let s = Matrix2::new(1.0, 0.1, 0.1, 2.0);
        let r = regularize_covariance_2x2(s);
        assert!((r - s).norm() < 1e-15);
    }

    // ── Literal regression cases, round 2 ────────────────────────────────
    //
    // These 5 survived the *first* version of `regularize_covariance_2x2`
    // (the one-shot analytical eigenvalue shift) — its own `mid - delta`
    // eigenvalue computation is itself a catastrophic-cancellation
    // subtraction for exactly this class of extreme-condition-number
    // matrix (RA/Dec correlation near ±1), and a mathematically-sufficient
    // shift could still read back as non-positive once `nalgebra`'s
    // `try_inverse()`/`compute_log_likelihood`'s own `a·d - b·b`
    // recomputed it independently. Captured from
    // `replay_propagation_failure_case`'s output on the *previous* fix.

    #[test]
    fn regression_traj_17843_night_2955_step_25() {
        let s = Matrix2::new(
            1523691.101822164,
            6069557.690412702,
            6069557.690412702,
            24177820.89374416,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_41272_night_2955_step_15() {
        let s = Matrix2::new(
            39158.23904514313,
            6520445.034503277,
            6520445.034503277,
            1085753713.2588253,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_23880_night_2953_step_22() {
        let s = Matrix2::new(
            91823.34661000967,
            2086934.8362370008,
            2086934.8362370008,
            47431259.82106919,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_4197_night_3128_step_60() {
        let s = Matrix2::new(
            251065.58563286153,
            -78181.24653050026,
            -78181.24653050026,
            24345.460544325702,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    #[test]
    fn regression_traj_18313_night_2954_step_19() {
        let s = Matrix2::new(
            530.9447328238009,
            -560.4428745307805,
            -560.4428745307805,
            591.5798692301181,
        );
        let r = regularize_covariance_2x2(s);
        assert_eq!(r[(0, 1)], r[(1, 0)]);
        assert!(r.determinant() > 0.0);
        assert!(try_invert_2x2(&r).is_some());
    }

    // ── Property-based tests ─────────────────────────────────────────────
    //
    // Same style as `tracking::association::score`'s `proptest!`
    // block (`proptest` is already a dev-dependency of this crate).

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn regularized_covariance_is_symmetric(
            a in -1e-3f64..1e-3,
            b in -1e-3f64..1e-3,
            d in -1e-3f64..1e-3,
        ) {
            let s = Matrix2::new(a, b, b + 1e-15, d); // mimics observed near-symmetric noise
            let r = regularize_covariance_2x2(s);
            prop_assert_eq!(r[(0, 1)], r[(1, 0)]);
        }

        #[test]
        fn regularized_covariance_is_positive_definite(
            a in -1e-3f64..1e-3,
            b in -1e-3f64..1e-3,
            d in -1e-3f64..1e-3,
        ) {
            let s = Matrix2::new(a, b, b, d);
            let r = regularize_covariance_2x2(s);
            prop_assert!(r.determinant() > 0.0);
            prop_assert!(r[(0, 0)] > 0.0);
            prop_assert!(r[(1, 1)] > 0.0);
            prop_assert!(try_invert_2x2(&r).is_some());
        }

        /// Extreme condition numbers (RA/Dec correlation approaching ±1, and
        /// a wide dynamic range between the two diagonal entries) — the
        /// class of input that defeated the first (analytical-shift-only)
        /// version of `regularize_covariance_2x2` — must still come out
        /// positive-definite *and* invertible via [`try_invert_2x2`].
        #[test]
        fn extreme_condition_number_is_still_regularized(
            a in 1e-6f64..1e9,
            d in 1e-6f64..1e9,
            corr in -0.999999f64..0.999999,
        ) {
            let b = corr * (a * d).sqrt();
            let s = Matrix2::new(a, b, b, d);
            let r = regularize_covariance_2x2(s);
            prop_assert!(r.determinant() > 0.0);
            prop_assert!(try_invert_2x2(&r).is_some());
        }

        /// Regularization only ever raises eigenvalues (never shrinks them) —
        /// checked against an independent eigenvalue formula, not the
        /// production code's own internals.
        #[test]
        fn regularization_never_shrinks_eigenvalues(
            a in -1e-3f64..1e-3,
            b in -1e-3f64..1e-3,
            d in -1e-3f64..1e-3,
        ) {
            let (lo_before, hi_before) = eigenvalues_2x2_symmetric(a, b, d);
            let s = Matrix2::new(a, b, b, d);
            let r = regularize_covariance_2x2(s);
            let (lo_after, hi_after) = eigenvalues_2x2_symmetric(r[(0, 0)], r[(0, 1)], r[(1, 1)]);
            prop_assert!(lo_after >= lo_before - 1e-18);
            prop_assert!(hi_after >= hi_before - 1e-18);
        }

        #[test]
        fn regularization_is_idempotent(
            a in -1e-3f64..1e-3,
            b in -1e-3f64..1e-3,
            d in -1e-3f64..1e-3,
        ) {
            let s = Matrix2::new(a, b, b, d);
            let once = regularize_covariance_2x2(s);
            let twice = regularize_covariance_2x2(once);
            prop_assert!((once - twice).norm() < 1e-9 * once.norm().max(1.0));
        }

        /// A comfortably positive-definite matrix (`|b| < 0.9*sqrt(a*d)`,
        /// `a`/`d` well above the round-off floor) must pass through
        /// unchanged — regularization should never perturb an already-sane
        /// covariance.
        #[test]
        fn well_conditioned_covariance_passes_through_unchanged(
            a in 1e-6f64..1e6,
            d in 1e-6f64..1e6,
            b_frac in -0.9f64..0.9,
        ) {
            let b = b_frac * (a * d).sqrt();
            let s = Matrix2::new(a, b, b, d);
            let r = regularize_covariance_2x2(s);
            prop_assert!((r - s).norm() < 1e-6 * s.norm().max(1.0));
        }
    }
}
