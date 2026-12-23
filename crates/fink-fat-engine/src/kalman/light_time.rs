//! The light-time delay `τ = ρ/c` between the emission of the light by the
//! object and its reception by the observer, solved by one fixed-point
//! iteration shared by [`predict`](super::predict) and
//! [`init`](super::init): the object is propagated to `t − τ`, its range
//! gives the next `τ`, until `τ` stops moving.

use nalgebra::Vector3;

use super::constants::C_AU_PER_DAY;

/// Maximum number of fixed-point refinements for the light-time delay `τ`
/// (see [`refine_light_time_tau`]). `ρ` is usually well constrained enough
/// that one refinement suffices (the original behaviour, preserved as
/// `max_iters = 2`), but this bounds a real convergence loop instead of
/// assuming it, so poorly-constrained states (a young lineage, or a fast
/// NEO-like `ρ̇`) get the extra iterations they need.
pub(crate) const LIGHT_TIME_MAX_ITERS: usize = 5;

/// Convergence tolerance on `τ` (days) for [`refine_light_time_tau`]. Loose
/// relative to `τ`'s own magnitude (minutes, i.e. ~1e-3 day for a typical
/// MBA) but tight enough that the residual along-track bias it leaves
/// behind (`tol_days × angular_rate`) is negligible at any realistic rate.
pub(crate) const LIGHT_TIME_TAU_TOL_DAYS: f64 = 1e-9;

/// Fixed-point refinement of the light-time delay `τ = ρ/c`: propagate the
/// object to the candidate emission epoch `t_prop - τ` via `propagate_at`,
/// measure the resulting range against the (reception-epoch) observer
/// position `r_obs_new`, and update `τ` accordingly — repeating until `τ`
/// stops moving (by more than `tol_days`) or `max_iters` is reached.
///
/// Generic over `propagate_at`/`extract_pos` so it can be driven by the
/// real two-body Kepler solver in production and by closed-form synthetic
/// motion models in tests — decoupling "is the light-time iteration itself
/// correct" from "is the Kepler solver correct".
///
/// Returns `(τ, last propagation result)`, with the invariant that `result`
/// is always `propagate_at(t_prop - τ)` for the returned `τ` — i.e. the
/// pair is always mutually consistent, never a stale `result` paired with
/// an unpropagated `τ` update.
pub(crate) fn refine_light_time_tau<R, E>(
    mut propagate_at: impl FnMut(f64) -> Result<R, E>,
    extract_pos: impl Fn(&R) -> Vector3<f64>,
    r_obs_new: Vector3<f64>,
    t_prop: f64,
    tau_init: f64,
    max_iters: usize,
    tol_days: f64,
) -> Result<(f64, R), E> {
    let mut tau = tau_init;
    let mut result = propagate_at(t_prop - tau)?;

    for _ in 1..max_iters {
        let rho_emit = (extract_pos(&result) - r_obs_new).norm();
        let tau_new = (rho_emit / C_AU_PER_DAY).max(0.0);
        if (tau_new - tau).abs() < tol_days {
            // `result` (propagated at the current `tau`) is already
            // self-consistent with the range it predicts — stop without a
            // wasted extra propagation.
            break;
        }
        tau = tau_new;
        result = propagate_at(t_prop - tau)?;
    }

    Ok((tau, result))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::kalman::test_support::{T0, circular_object, observer_at};

    #[test]
    fn the_speed_of_light_is_outfits() {
        assert!((C_AU_PER_DAY - outfit::VLIGHT_AU).abs() < 1e-12 * C_AU_PER_DAY);
    }

    proptest! {
        /// The returned `τ` is the light time of the returned state, to the
        /// tolerance: `|τ − ρ(t − τ)/c| < tol`.
        #[test]
        fn the_delay_is_a_fixed_point(
            a in 0.8f64..40.0,
            inclination in 0.0f64..1.0,
            dt in -200.0f64..200.0,
        ) {
            let object = circular_object(a, inclination);
            let t = T0 + dt;
            let observer = observer_at(t).position;
            let (tau, state) = refine_light_time_tau(
                |t_emit| {
                    outfit::kepler::propagate_universal(
                        &object.pos,
                        &object.vel,
                        T0,
                        t_emit,
                        Default::default(),
                    )
                },
                |result| result.r1,
                observer,
                t,
                0.0,
                LIGHT_TIME_MAX_ITERS,
                LIGHT_TIME_TAU_TOL_DAYS,
            )
            .expect("a circular orbit propagates");
            let rho = (state.r1 - observer).norm();
            prop_assert!((tau - rho / C_AU_PER_DAY).abs() < 10.0 * LIGHT_TIME_TAU_TOL_DAYS);
        }
    }
}
