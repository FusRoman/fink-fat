//! Measurement update: fold one sky measurement into a [`KalmanFilter`].
//!
//! With the linear measurement model $h(\mathbf{x}) = (\alpha, \delta)$ and
//! the constant Jacobian $H = [\,I_2 \;|\; 0\,]$ ([`OBSERVATION_JACOBIAN`]),
//! from the [`Innovation`] `(ν, S)`:
//!
//! $$K = P^- H^\top S^{-1}, \qquad \mathbf{x}^+ = \mathbf{x}^- + K\,\nu, \qquad
//!   P^+ = (I - KH)\,P^-\,(I - KH)^\top + K R K^\top$$
//!
//! The covariance is updated in **Joseph form**, which keeps it symmetric
//! and positive definite numerically. The measurement model being exact and
//! linear, this is a standard (non-extended) Kalman update. Two safeguards
//! follow: the NIS enters an exponential moving average
//! ([`NIS_EMA_ALPHA`]) that drives the adaptive inflation of the next
//! prediction, and the angular variances are floored
//! ([`apply_angular_variance_floor`]).

use std::f64::consts::TAU;

use nalgebra::{Matrix2, Matrix2x6, Matrix6, Matrix6x2};

use super::{config::KalmanConfig, filter::KalmanFilter, innovation::Innovation};

/// Smoothing factor for the exponential moving average (EMA) of the NIS.
///
/// With `α = 2 / (N + 1)`, the value `0.4` corresponds to an effective window
/// of `N ≈ 4` update steps. The EMA is deliberately **step-based**, not
/// time-based: it smooths over recent *observations* so a single astrometric
/// outlier cannot, on its own, drive the adaptive inflation — while the
/// irregular time gaps of a survey cadence leave the smoothing unaffected.
pub const NIS_EMA_ALPHA: f64 = 0.4;

/// Observation Jacobian $H \in \mathbb{R}^{2 \times 6}$ for the attributable
/// measurement model.
///
/// # Model
///
/// In **attributable coordinates** the state vector is
///
/// $$\mathbf{x} = (\alpha,\, \delta,\, \dot{\alpha},\, \dot{\delta},\, \rho,\, \dot{\rho})^\top$$
///
/// and a single astrometric observation provides $\mathbf{z} = (\alpha, \delta)$.
/// The observation function is therefore the linear projection
///
/// $$h(\mathbf{x}) = (x_0,\, x_1) = (\alpha,\, \delta)$$
///
/// whose Jacobian is the **constant** selection matrix
///
/// $$H = \begin{pmatrix} 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 & 0 & 0 \end{pmatrix}$$
///
/// This is the central advantage of the attributable parameterization: the
/// measurement model is exact and linear, so the update step introduces no
/// linearization error and $H$ depends neither on the current state nor on the
/// observer geometry.
///
pub const OBSERVATION_JACOBIAN: Matrix2x6<f64> = Matrix2x6::new(
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // ∂α_obs / ∂x
    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // ∂δ_obs / ∂x
);

use crate::logging::LogTarget;

/// Structured log events for the KF measurement update (innovation, gain,
/// NIS, state/covariance update). See [`crate::logging`] for the `.emit()`
/// pattern.
pub enum UpdateEvent {
    Innovation {
        innovation_ra_arcsec: f64,
        innovation_dec_arcsec: f64,
    },
    InnovationCovariance {
        s_00: f64,
        s_11: f64,
        s_det: f64,
    },
    NisCheck {
        nis: f64,
        nis_expected: f64,
        within_95pct_bounds: bool,
    },
    NisExceedsBound {
        nis: f64,
        innovation_ra_arcsec: f64,
        innovation_dec_arcsec: f64,
    },
    NisEma {
        nis: f64,
        nis_ema: f64,
    },
    KalmanGain {
        k_frobenius: f64,
    },
    UpdatedState {
        ra_deg: f64,
        dec_deg: f64,
        ra_dot_rad_per_d: f64,
        dec_dot_rad_per_d: f64,
        rho_au: f64,
        rho_dot_au_per_d: f64,
    },
    UpdatedCovariance {
        trace_before: f64,
        trace_after: f64,
        var_ra_after: f64,
        var_dec_after: f64,
        var_rho_after: f64,
    },
    Complete,
}

crate::impl_log_target!(
    UpdateEvent,
    "update",
    "Kalman measurement update: innovation, gain, NIS, state/covariance update",
    [tracing::Level::TRACE]
);

impl UpdateEvent {
    pub fn emit(&self) {
        use UpdateEvent::*;
        match self {
            Innovation {
                innovation_ra_arcsec,
                innovation_dec_arcsec,
            } => tracing::trace!(
                target: UpdateEvent::TARGET, innovation_ra_arcsec, innovation_dec_arcsec,
                "Innovation ν = z − h(x⁻)"
            ),
            InnovationCovariance { s_00, s_11, s_det } => tracing::trace!(
                target: UpdateEvent::TARGET, s_00, s_11, s_det, "Innovation covariance S"
            ),
            NisCheck {
                nis,
                nis_expected,
                within_95pct_bounds,
            } => tracing::trace!(
                target: UpdateEvent::TARGET, nis, nis_expected, within_95pct_bounds,
                "NIS check — χ²(2) @ 95 %: [0.05, 7.38]"
            ),
            NisExceedsBound {
                nis,
                innovation_ra_arcsec,
                innovation_dec_arcsec,
            } => tracing::trace!(
                target: UpdateEvent::TARGET, nis, innovation_ra_arcsec, innovation_dec_arcsec,
                "Filter inconsistency: NIS exceeds χ²(2) 95% upper bound — \
                 covariance likely too small (overconfident filter)"
            ),
            NisEma { nis, nis_ema } => tracing::trace!(
                target: UpdateEvent::TARGET, nis, nis_ema,
                "NIS exponential moving average (drives adaptive inflation)"
            ),
            KalmanGain { k_frobenius } => tracing::trace!(
                target: UpdateEvent::TARGET, k_frobenius, "Kalman gain K (Frobenius norm)"
            ),
            UpdatedState {
                ra_deg,
                dec_deg,
                ra_dot_rad_per_d,
                dec_dot_rad_per_d,
                rho_au,
                rho_dot_au_per_d,
            } => tracing::trace!(
                target: UpdateEvent::TARGET, ra_deg, dec_deg, ra_dot_rad_per_d, dec_dot_rad_per_d, rho_au, rho_dot_au_per_d,
                "Updated attributable state x⁺"
            ),
            UpdatedCovariance {
                trace_before,
                trace_after,
                var_ra_after,
                var_dec_after,
                var_rho_after,
            } => tracing::trace!(
                target: UpdateEvent::TARGET, trace_before, trace_after, var_ra_after, var_dec_after, var_rho_after,
                "Covariance trace/variances before and after update (Joseph form)"
            ),
            Complete => tracing::trace!(target: UpdateEvent::TARGET, "KF update complete."),
        }
    }

    pub fn span(epoch: f64) -> tracing::Span {
        tracing::trace_span!(target: UpdateEvent::TARGET, "kf_update", epoch)
    }
}

/// Floor the angular-position variances `covariance[(0,0)]`/`[(1,1)]` at
/// `ratio * r_mat[(i,i)]`, in place.
///
/// Nothing else in the update pipeline stops `Var(α)`/`Var(δ)` from
/// shrinking arbitrarily far below the astrometric noise floor `R` — a run
/// of closely-spaced real updates (e.g. several exposures in the same
/// visit) can do this in a handful of steps. Once that happens, `S =
/// P[0:2,0:2] + R` approaches `R` from above, `S⁻¹` grows very large, and
/// even a modest ρ↔angle covariance in `P` gets amplified into a
/// destabilizing correction on ρ (see the `min_angular_variance_ratio` doc
/// on [`crate::engine_config::kalman_context::KalmanContext`]'s
/// `KalmanConfig` for the investigation this responds to).
///
/// Only the diagonal is touched — same philosophy as
/// [`regularize_covariance_2x2`](super::sky::regularize_covariance_2x2) for `S`: don't touch the cross-terms,
/// just keep the variance itself physically defensible. `ratio <= 0.0` is
/// a no-op (disables the floor).
pub fn apply_angular_variance_floor(
    covariance: &mut Matrix6<f64>,
    r_mat: &Matrix2<f64>,
    ratio: f64,
) {
    let min_var_ra = r_mat[(0, 0)] * ratio;
    let min_var_dec = r_mat[(1, 1)] * ratio;
    if covariance[(0, 0)] < min_var_ra {
        covariance[(0, 0)] = min_var_ra;
    }
    if covariance[(1, 1)] < min_var_dec {
        covariance[(1, 1)] = min_var_dec;
    }
}

/// The body of [`KalmanFilter::update`]: `kf` updated with the measurement
/// `innovation` was computed from (see the [module doc](self)).
pub(crate) fn apply_update(
    kf: &KalmanFilter,
    config: &KalmanConfig,
    innovation: &Innovation,
) -> KalmanFilter {
    let _enter = UpdateEvent::span(kf.epoch).entered();

    let residual = innovation.residual();
    UpdateEvent::Innovation {
        innovation_ra_arcsec: residual[0].to_degrees() * 3600.0,
        innovation_dec_arcsec: residual[1].to_degrees() * 3600.0,
    }
    .emit();
    let innovation_covariance = innovation.covariance();
    UpdateEvent::InnovationCovariance {
        s_00: innovation_covariance[(0, 0)],
        s_11: innovation_covariance[(1, 1)],
        s_det: innovation_covariance.determinant(),
    }
    .emit();

    // ── NIS (Normalized Innovation Squared) ─────────────────────────────────
    // NIS = νᵀ S⁻¹ ν ~ χ²(dim_z) under filter consistency.
    // With dim(z) = 2: E[NIS] = 2, 95% bounds ≈ [0.05, 7.38].
    // NIS >> 7.38 repeatedly → filter overconfident (P too small).
    // NIS << 0.05 repeatedly → filter underconfident (P too large).
    let nis = innovation.d2();
    UpdateEvent::NisCheck {
        nis,
        nis_expected: 2.0,
        within_95pct_bounds: (0.05..=7.38).contains(&nis),
    }
    .emit();
    if nis > 7.38 {
        UpdateEvent::NisExceedsBound {
            nis,
            innovation_ra_arcsec: residual[0].to_degrees() * 3600.0,
            innovation_dec_arcsec: residual[1].to_degrees() * 3600.0,
        }
        .emit();
    }

    // ── Smoothed NIS (EMA) for adaptive covariance inflation ────────────────
    // Seeded with the first raw NIS when no history exists yet; read by the
    // *next* prediction to decide whether the covariance must be re-inflated
    // (fading-memory filter).
    let nis_ema = next_nis_ema(kf.nis_ema, nis);
    UpdateEvent::NisEma { nis, nis_ema }.emit();

    // ── Kalman gain K = P⁻ Hᵀ S⁻¹ ──────────────────────────────────────────
    let h_mat = OBSERVATION_JACOBIAN;
    let kalman_gain: Matrix6x2<f64> =
        kf.covariance * h_mat.transpose() * innovation.covariance_inv();
    UpdateEvent::KalmanGain {
        k_frobenius: kalman_gain.norm(),
    }
    .emit();

    // ── Updated state x⁺ = x⁻ + K ν ────────────────────────────────────────
    let mut updated_state = kf.state + kalman_gain * residual;
    // Keep RA in [0, 2π), the convention of the prediction.
    updated_state[0] = updated_state[0].rem_euclid(TAU);
    UpdateEvent::UpdatedState {
        ra_deg: updated_state[0].to_degrees(),
        dec_deg: updated_state[1].to_degrees(),
        ra_dot_rad_per_d: updated_state[2],
        dec_dot_rad_per_d: updated_state[3],
        rho_au: updated_state[4],
        rho_dot_au_per_d: updated_state[5],
    }
    .emit();

    // ── Updated covariance (Joseph form) ───────────────────────────────────
    // P⁺ = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ
    let r_mat = innovation.noise();
    let i_minus_kh = Matrix6::identity() - kalman_gain * h_mat;
    let mut updated_covariance = i_minus_kh * kf.covariance * i_minus_kh.transpose()
        + kalman_gain * r_mat * kalman_gain.transpose();
    // The floor follows the detection's own noise, not R_eff: the model
    // noise must not keep P from tightening below σ_model.
    apply_angular_variance_floor(
        &mut updated_covariance,
        &innovation.detection_noise(),
        config.min_angular_variance_ratio,
    );
    UpdateEvent::UpdatedCovariance {
        trace_before: kf.covariance.trace(),
        trace_after: updated_covariance.trace(),
        var_ra_after: updated_covariance[(0, 0)],
        var_dec_after: updated_covariance[(1, 1)],
        var_rho_after: updated_covariance[(4, 4)],
    }
    .emit();
    UpdateEvent::Complete.emit();

    KalmanFilter {
        state: updated_state,
        covariance: updated_covariance,
        nis_ema: Some(nis_ema),
        ..*kf
    }
}

/// The NIS EMA after an update of NIS `nis`: `nis` itself for a filter
/// without history, `α · nis + (1 − α) · previous` otherwise
/// (`α` = [`NIS_EMA_ALPHA`]).
pub fn next_nis_ema(previous: Option<f64>, nis: f64) -> f64 {
    match previous {
        Some(prev) => NIS_EMA_ALPHA * nis + (1.0 - NIS_EMA_ALPHA) * prev,
        None => nis,
    }
}

#[cfg(test)]
mod angular_variance_floor_tests {
    use super::*;

    fn identity_r(sigma_ra2: f64, sigma_dec2: f64) -> Matrix2<f64> {
        Matrix2::new(sigma_ra2, 0.0, 0.0, sigma_dec2)
    }

    #[test]
    fn floors_a_collapsed_variance() {
        let mut p = Matrix6::identity() * 1e-20;
        let r = identity_r(1e-12, 1e-12);
        apply_angular_variance_floor(&mut p, &r, 1e-4);
        assert_eq!(p[(0, 0)], 1e-12 * 1e-4);
        assert_eq!(p[(1, 1)], 1e-12 * 1e-4);
    }

    #[test]
    fn leaves_a_comfortably_wide_variance_unchanged() {
        let mut p = Matrix6::identity() * 1e-3;
        let r = identity_r(1e-12, 1e-12);
        apply_angular_variance_floor(&mut p, &r, 1e-4);
        assert_eq!(p[(0, 0)], 1e-3);
        assert_eq!(p[(1, 1)], 1e-3);
    }

    #[test]
    fn zero_ratio_disables_the_floor() {
        let mut p = Matrix6::zeros();
        let r = identity_r(1e-12, 1e-12);
        apply_angular_variance_floor(&mut p, &r, 0.0);
        assert_eq!(p[(0, 0)], 0.0);
        assert_eq!(p[(1, 1)], 0.0);
    }

    #[test]
    fn does_not_touch_other_entries() {
        let mut p =
            Matrix6::from_diagonal(&nalgebra::Vector6::new(1e-10, 1e-10, 5.0, 6.0, 7.0, 8.0));
        let r = identity_r(1e-12, 1e-12);
        apply_angular_variance_floor(&mut p, &r, 1e-4);
        assert_eq!(p[(2, 2)], 5.0);
        assert_eq!(p[(3, 3)], 6.0);
        assert_eq!(p[(4, 4)], 7.0);
        assert_eq!(p[(5, 5)], 8.0);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn floored_variance_is_never_below_the_floor(
            var_ra in 0.0f64..1e-2,
            var_dec in 0.0f64..1e-2,
            sigma_ra2 in 1e-14f64..1e-8,
            sigma_dec2 in 1e-14f64..1e-8,
            ratio in 0.0f64..1.0,
        ) {
            let mut p = Matrix6::identity();
            p[(0, 0)] = var_ra;
            p[(1, 1)] = var_dec;
            let r = identity_r(sigma_ra2, sigma_dec2);
            apply_angular_variance_floor(&mut p, &r, ratio);
            prop_assert!(p[(0, 0)] >= sigma_ra2 * ratio - 1e-30);
            prop_assert!(p[(1, 1)] >= sigma_dec2 * ratio - 1e-30);
        }

        #[test]
        fn floor_never_lowers_an_already_wider_variance(
            var_ra in 0.0f64..1e-2,
            var_dec in 0.0f64..1e-2,
            sigma_ra2 in 1e-14f64..1e-8,
            sigma_dec2 in 1e-14f64..1e-8,
            ratio in 0.0f64..1.0,
        ) {
            let mut p = Matrix6::identity();
            p[(0, 0)] = var_ra;
            p[(1, 1)] = var_dec;
            let r = identity_r(sigma_ra2, sigma_dec2);
            apply_angular_variance_floor(&mut p, &r, ratio);
            prop_assert!(p[(0, 0)] >= var_ra);
            prop_assert!(p[(1, 1)] >= var_dec);
        }
    }
}
