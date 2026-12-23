//! The fit: one two-body orbit through the seed and the candidate.
//!
//! The orbit goes through the seed's last detection (the anchor, `A₂`) and
//! is fitted to the three others: the seed's first (`A₁`) and the
//! candidate's two ends (`B₁`, `B₂`). Its parameters are
//! `q = (log₁₀ ρ, ρ̇, δα̇, δδ̇)`: the distance and range rate at `A₂`, and a
//! correction to the seed's measured rate (deg/day, east and north).
//!
//! 1. **Starts** ([`analytic_starts`]): at a fixed `ρ` the Lagrange model is
//!    affine in `(ρ̇, δα̇, δδ̇)` ([`SeedModel::fg_affine`]), so the fit is a
//!    linear least-squares problem; its residual is scanned over `log₁₀ ρ`
//!    and its two best local minima refined by golden section.
//! 2. **Fit** ([`fit_chi`]): Levenberg–Marquardt on the exact two-body
//!    propagation, with its analytic Jacobian, residuals weighted by their
//!    errors: it minimizes `χ²`.
//!
//! The verdict is the normalized `χ = √(χ²/6)` of the six residuals.

use fink_fat_orbit::ObserverState;
use nalgebra::{Matrix3, Matrix4, Matrix6x4, Vector3, Vector4};

use crate::seeding::{
    inter_night::seed_model::{FgRho, SeedModel},
    sky::{ARCSEC, Tangent},
    tracklet::{Tracklet, TrackletEnd},
};

/// Golden-section iterations of the analytic starts over `log₁₀ ρ`.
const GOLDEN_ITERS: usize = 12;
/// Local minima of the analytic fit kept as starts.
const N_STARTS: usize = 2;
/// A start whose analytic RMS exceeds this (arcsec) is not fitted: the
/// exact fit cannot bring it under the cut.
const ANALYTIC_GATE_ARCSEC: f64 = 5.0;
/// Levenberg–Marquardt: largest number of iterations.
const MAX_ITERATIONS: usize = 50;
/// Levenberg–Marquardt: largest number of damping increases per iteration.
const MAX_DAMPING_STEPS: usize = 10;
/// Levenberg–Marquardt: initial damping.
const INITIAL_DAMPING: f64 = 1e-3;
/// Stop when an accepted step lowers the RMS by less than this fraction…
const STALL: f64 = 1e-2;
/// …and the RMS is above this (arcsec, divided by the smallest error).
const STALL_FLOOR_ARCSEC: f64 = 2.0;
/// Stop when the χ, extrapolated linearly from the last three iterations
/// with this safety factor, cannot reach [`CHI_PROJECT`] times the cut
/// within the iterations left.
const PROJECT_SAFETY: f64 = 4.0;
/// See [`PROJECT_SAFETY`].
const CHI_PROJECT: f64 = 5.0;
/// Stop below this normalized χ: the fit is exact.
const CHI_EXACT: f64 = 1e-4;
/// Bound-interval iterations of the analytic fit at one `ρ`.
const BOUND_ITERS: usize = 8;

/// One radian per degree: the rate corrections of `q` are in deg/day.
const DEG: f64 = std::f64::consts::PI / 180.0;

/// One detection fitted: epoch, tangent plane at the detection and observer.
#[derive(Clone, Copy, Debug)]
struct Target {
    epoch: f64,
    plane: Tangent,
    observer: ObserverState,
}

impl Target {
    fn of(end: &TrackletEnd, observer: ObserverState) -> Self {
        Self {
            epoch: end.epoch,
            plane: Tangent::new(end.ra, end.dec),
            observer,
        }
    }
}

/// The three detections fitted (`A₁`, `B₁`, `B₂`), and the error of their
/// residuals.
#[derive(Clone, Copy, Debug)]
pub struct FitProblem {
    targets: [Target; 3],
    /// Error of each detection's residuals, arcsec: its own astrometric
    /// error, that of the anchor `A₂` (the orbit goes through it) and the
    /// model error, in quadrature.
    sigma: [f64; 3],
}

impl FitProblem {
    /// The fit of `seed` and `candidate`.
    ///
    /// # Arguments
    ///
    /// - `seed`, `seed_first` — the seed and the observer's state at its
    ///   first detection (its last one is the model's).
    /// - `candidate`, `candidate_ends` — the candidate and the observer's
    ///   states at its first and last detections.
    /// - `model_sigma` — model error, rad.
    pub fn new(
        seed: &Tracklet,
        seed_first: ObserverState,
        candidate: &Tracklet,
        candidate_ends: (ObserverState, ObserverState),
        model_sigma: f64,
    ) -> Self {
        let (s, c) = (&seed.kinematics, &candidate.kinematics);
        let error = |sigma: f64| {
            (sigma / ARCSEC)
                .hypot(s.last.sigma / ARCSEC)
                .hypot(model_sigma / ARCSEC)
        };
        Self {
            targets: [
                Target::of(&s.first, seed_first),
                Target::of(&c.first, candidate_ends.0),
                Target::of(&c.last, candidate_ends.1),
            ],
            sigma: [
                error(s.first.sigma),
                error(c.first.sigma),
                error(c.last.sigma),
            ],
        }
    }
}

/// The analytic fit at `ρ`: its RMS (arcsec) and its parameters `q`, the
/// range rate held in its bound interval; `None` when no bound start exists
/// or a detection is behind the observer.
fn analytic_at(model: &SeedModel, rho: f64, problem: &FitProblem) -> Option<(f64, Vector4<f64>)> {
    let c: FgRho = model.fg_rho(rho);
    let (mut ata, mut atb, mut btb) = (Matrix3::zeros(), Vector3::zeros(), 0.0);
    for target in &problem.targets {
        let (p, q) = model.fg_affine(&c, target.epoch - model.t0);
        let p = p - target.observer.position;
        let plane = &target.plane;
        let depth = p.dot(&plane.u0);
        if depth <= 0.0 || depth.is_nan() {
            return None;
        }
        for axis in [plane.east, plane.north] {
            let row = q.transpose() * axis / depth;
            let b = -p.dot(&axis) / depth;
            ata += row * row.transpose();
            atb += row * b;
            btb += b * b;
        }
    }
    let mut y = ata.cholesky()?.solve(&atb);
    // ρ̇ is barely constrained at short delays: the least-squares one can
    // be unbound, which the exact fit refuses. It is held in the bound
    // interval, which depends on the rate corrections through
    // dv = ρ (east δα̇ + north δδ̇): re-solving them moves it, by a lot at
    // large ρ. Iterate until the start lies inside the interval of its own
    // rate corrections; give up on this ρ otherwise.
    let sub = ata.fixed_view::<2, 2>(1, 1).into_owned().cholesky()?;
    let mut inside = false;
    for _ in 0..BOUND_ITERS {
        let dv = (model.east * y[1] + model.north * y[2]) * rho;
        let (lo, hi) = model.rho_dot_bound(&c, &dv)?;
        if (lo..=hi).contains(&y[0]) {
            inside = true;
            break;
        }
        let rho_dot = y[0].clamp(lo, hi);
        let rhs = atb.fixed_rows::<2>(1) - ata.fixed_view::<2, 1>(1, 0) * rho_dot;
        let rates = sub.solve(&rhs);
        y = Vector3::new(rho_dot, rates[0], rates[1]);
    }
    if !inside {
        return None;
    }
    let ss = (btb - 2.0 * y.dot(&atb) + y.dot(&(ata * y))).max(0.0);
    let rms = (ss / 6.0).sqrt() / ARCSEC;
    rms.is_finite()
        .then(|| (rms, Vector4::new(rho.log10(), y[0], y[1] / DEG, y[2] / DEG)))
}

/// Starts of the fit: the local minima over `log₁₀ ρ` of the analytic fit,
/// on the band's scan, refined by golden section; at most two, by increasing
/// RMS (arcsec).
pub fn analytic_starts(
    model: &SeedModel,
    scan: &[FgRho],
    problem: &FitProblem,
) -> Vec<(f64, Vector4<f64>)> {
    let log_rho: Vec<f64> = scan.iter().map(|c| c.rho.log10()).collect();
    let at = |l: f64| analytic_at(model, 10f64.powf(l), problem);
    let values: Vec<Option<(f64, Vector4<f64>)>> = log_rho.iter().map(|&l| at(l)).collect();
    let rms = |k: usize| values[k].map_or(f64::INFINITY, |v| v.0);
    let mut minima: Vec<usize> = (0..log_rho.len())
        .filter(|&k| {
            let left = if k > 0 { rms(k - 1) } else { f64::INFINITY };
            let right = if k + 1 < log_rho.len() {
                rms(k + 1)
            } else {
                f64::INFINITY
            };
            rms(k) <= left && rms(k) <= right && rms(k).is_finite()
        })
        .collect();
    minima.sort_by(|&a, &b| rms(a).total_cmp(&rms(b)));
    minima.truncate(N_STARTS);
    // Golden section on [l(k−1), l(k+1)]: the fit polishes the result, a
    // rough minimum is enough.
    let golden = 0.5 * (5f64.sqrt() - 1.0);
    let value = |l: f64| at(l).map_or(f64::INFINITY, |v| v.0);
    let mut starts: Vec<(f64, Vector4<f64>)> = minima
        .into_iter()
        .filter_map(|k| {
            let (mut a, mut b) = (
                log_rho[k.saturating_sub(1)],
                log_rho[(k + 1).min(log_rho.len() - 1)],
            );
            let (mut c, mut d) = (b - golden * (b - a), a + golden * (b - a));
            let (mut fc, mut fd) = (value(c), value(d));
            for _ in 0..GOLDEN_ITERS {
                if fc < fd {
                    (b, d, fd) = (d, c, fc);
                    c = b - golden * (b - a);
                    fc = value(c);
                } else {
                    (a, c, fc) = (c, d, fd);
                    d = a + golden * (b - a);
                    fd = value(d);
                }
            }
            [values[k], at(0.5 * (a + b))]
                .into_iter()
                .flatten()
                .min_by(|x, y| x.0.total_cmp(&y.0))
        })
        .collect();
    starts.sort_by(|a, b| a.0.total_cmp(&b.0));
    starts
}

/// What a fit did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOutcome {
    /// Normalized χ of the best fit; infinite when none converged.
    pub chi: f64,
    /// Levenberg–Marquardt fits run.
    pub fits: u64,
    /// Levenberg–Marquardt iterations, over every fit.
    pub iterations: u64,
}

/// Fit from the analytic starts, best first, until one reaches `chi_max`.
///
/// # Returns
///
/// The smallest χ over the starts fitted. A start whose analytic RMS is
/// above 5″ ends the search: the later ones are worse.
pub fn fit_chi(
    model: &SeedModel,
    scan: &[FgRho],
    problem: &FitProblem,
    chi_max: f64,
) -> FitOutcome {
    let mut outcome = FitOutcome {
        chi: f64::INFINITY,
        fits: 0,
        iterations: 0,
    };
    for (rms, q0) in analytic_starts(model, scan, problem) {
        if rms > ANALYTIC_GATE_ARCSEC {
            break;
        }
        let (chi, iterations) = levenberg_marquardt(model, q0, problem, chi_max);
        outcome.fits += 1;
        outcome.iterations += iterations;
        outcome.chi = outcome.chi.min(chi);
        if outcome.chi <= chi_max {
            break;
        }
    }
    outcome
}

/// Weighted residuals (χ units) of the three detections, and their
/// Jacobian with respect to `q`, by exact propagation.
fn residuals(
    model: &SeedModel,
    q: &Vector4<f64>,
    problem: &FitProblem,
) -> Option<([f64; 6], Matrix6x4<f64>)> {
    let m = model.with_rate_offset(q[2] * DEG, q[3] * DEG);
    let x = [q[0], q[1]];
    // ∂(r₀, v₀)/∂q: (log₁₀ ρ, ρ̇) from the model, then the rate corrections.
    let rho = 10f64.powf(q[0]);
    let mut dstate = Matrix6x4::zeros();
    dstate
        .fixed_view_mut::<6, 2>(0, 0)
        .copy_from(&m.state_jacobian(x));
    dstate
        .fixed_view_mut::<3, 1>(3, 2)
        .copy_from(&(m.east * (rho * DEG)));
    dstate
        .fixed_view_mut::<3, 1>(3, 3)
        .copy_from(&(m.north * (rho * DEG)));
    let mut f = [0.0; 6];
    let mut jacobian = Matrix6x4::zeros();
    for (k, target) in problem.targets.iter().enumerate() {
        let ((xi, eta), s) = m.sky_partials(x, target.epoch, &target.observer, &target.plane)?;
        let w = 1.0 / (problem.sigma[k] * ARCSEC);
        f[2 * k] = xi * w;
        f[2 * k + 1] = eta * w;
        let j = s * dstate * w;
        jacobian.fixed_view_mut::<2, 4>(2 * k, 0).copy_from(&j);
    }
    Some((f, jacobian))
}

/// Levenberg–Marquardt from `q0`, with Marquardt's diagonal scaling.
///
/// # Returns
///
/// The normalized χ reached (infinite if the start does not propagate) and
/// the number of iterations.
fn levenberg_marquardt(
    model: &SeedModel,
    q0: Vector4<f64>,
    problem: &FitProblem,
    chi_max: f64,
) -> (f64, u64) {
    let chi_of = |f: &[f64; 6]| (f.iter().map(|v| v * v).sum::<f64>() / 6.0).sqrt();
    let Some((mut f, mut jacobian)) = residuals(model, &q0, problem) else {
        return (f64::INFINITY, 0);
    };
    let s_min = problem.sigma.iter().copied().fold(f64::INFINITY, f64::min);
    let stall_floor = STALL_FLOOR_ARCSEC / s_min;
    let project_cut = chi_max * CHI_PROJECT;
    let mut q = q0;
    let mut damping = INITIAL_DAMPING;
    let mut trajectory = vec![chi_of(&f)];
    let mut iterations = 0;
    for _ in 0..MAX_ITERATIONS {
        iterations += 1;
        let jtj = jacobian.transpose() * jacobian;
        let jtf = jacobian.transpose() * nalgebra::Vector6::from(f);
        let scale = Matrix4::from_diagonal(&jtj.diagonal().map(|d: f64| d.max(1e-12)));
        let chi_old = chi_of(&f);
        let mut improved = false;
        for _ in 0..MAX_DAMPING_STEPS {
            let Some(dq) = (jtj + scale * damping).lu().solve(&(-jtf)) else {
                break;
            };
            if let Some((f_new, j_new)) = residuals(model, &(q + dq), problem)
                && chi_of(&f_new) < chi_of(&f)
            {
                q += dq;
                f = f_new;
                jacobian = j_new;
                damping = (damping / 5.0).max(1e-9);
                improved = true;
                break;
            }
            damping *= 4.0;
        }
        let chi = chi_of(&f);
        trajectory.push(chi);
        if !improved || chi < CHI_EXACT {
            break;
        }
        let n = trajectory.len() - 1;
        if n >= 4 {
            let rate = (trajectory[n - 3] - chi) / 3.0;
            if chi - PROJECT_SAFETY * rate * (MAX_ITERATIONS - n) as f64 > project_cut {
                break;
            }
        }
        if 1.0 - chi / chi_old < STALL && chi > stall_floor {
            break;
        }
    }
    (chi_of(&f), iterations)
}

#[cfg(test)]
mod tests {
    use outfit::kepler::{SolverType, propagate_universal};

    use super::*;
    use crate::seeding::{inter_night::seed_model::tests::model, sky::radec};

    /// The detections of an orbit of the model, at `A₁` (−20 min), `B₁` and
    /// `B₂` (6 days later, 30 min apart), all seen from a fixed observer.
    fn problem_of(m: &SeedModel, x: [f64; 2]) -> FitProblem {
        let (r, v) = m.state(x);
        let target = |t: f64| {
            let observer = ObserverState {
                position: m.obs0.position + m.obs0.velocity * (t - m.t0),
                velocity: m.obs0.velocity,
            };
            let p = propagate_universal(&r, &v, m.t0, t, SolverType::default())
                .unwrap()
                .r1
                - observer.position;
            let (ra, dec) = radec(&p);
            Target {
                epoch: t,
                plane: Tangent::new(ra, dec),
                observer,
            }
        };
        FitProblem {
            targets: [
                target(m.t0 - 20.0 / 1440.0),
                target(m.t0 + 6.0),
                target(m.t0 + 6.0 + 30.0 / 1440.0),
            ],
            sigma: [0.1, 0.1, 0.1],
        }
    }

    /// A noiseless orbit of the band fits: the analytic start is close and
    /// the exact fit brings χ near zero.
    #[test]
    fn an_orbit_of_the_band_fits() {
        let base = model();
        let nodes = base.band_nodes(1.0, 5.0);
        let x = nodes[nodes.len() / 2];
        // The truth's sky rate at A₂ is the model's: the anchor is exact.
        let problem = problem_of(&base, x);
        let scan = crate::seeding::inter_night::corridor::scan(&base, (1.0, 5.0));
        let starts = analytic_starts(&base, &scan, &problem);
        assert!(!starts.is_empty());
        assert!(starts[0].0 < ANALYTIC_GATE_ARCSEC, "{}″", starts[0].0);
        let outcome = fit_chi(&base, &scan, &problem, 2.0);
        assert!(outcome.chi < 1.0, "χ {}", outcome.chi);
        assert!(outcome.fits >= 1);
    }

    /// The analytic Jacobian of the residuals matches central differences.
    #[test]
    fn residual_jacobian_matches_central_differences() {
        let m = model();
        let nodes = m.band_nodes(1.0, 5.0);
        let problem = problem_of(&m, nodes[nodes.len() / 3]);
        let q = Vector4::new(0.3, 0.001, 1e-3, -2e-3);
        let (_, jacobian) = residuals(&m, &q, &problem).unwrap();
        let h = [1e-6, 1e-7, 1e-6, 1e-6];
        for c in 0..4 {
            let (mut qp, mut qm) = (q, q);
            qp[c] += h[c];
            qm[c] -= h[c];
            let (fp, _) = residuals(&m, &qp, &problem).unwrap();
            let (fm, _) = residuals(&m, &qm, &problem).unwrap();
            let scale = jacobian.column(c).norm();
            for i in 0..6 {
                let fd = (fp[i] - fm[i]) / (2.0 * h[c]);
                assert!(
                    (jacobian[(i, c)] - fd).abs() <= 1e-5 * scale + 1e-6,
                    "row {i} column {c}: {} vs {fd}",
                    jacobian[(i, c)]
                );
            }
        }
    }
}
