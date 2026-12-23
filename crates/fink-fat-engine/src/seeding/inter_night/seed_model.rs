//! The orbits of a seed tracklet over its admissible region.
//!
//! At the epoch `t₀` of the seed's last detection, its line of sight `u`,
//! the angular velocity `w` of that line of sight on the sky and the
//! observer's heliocentric state `(r_obs, v_obs)` are known. An orbit is then
//! fixed by the topocentric distance `ρ` and the range rate `ρ̇`:
//!
//! $$\mathbf r = \mathbf r_\text{obs} + \rho\,\mathbf u, \qquad
//!   \mathbf v = \mathbf v_\text{obs} + \rho\,\mathbf w + \dot\rho\,\mathbf u.$$
//!
//! The parameters are `x = (log₁₀ ρ, ρ̇)`, `ρ` in au, `ρ̇` in au/day. Only
//! orbits bound to the Sun are admitted.
//!
//! Over the fifteen nights of the search window, the predictions of the
//! inter-night search come from a third-order Lagrange series
//! ([`SeedModel::fg_line`], [`SeedModel::fg_affine`]): no propagation, and
//! positions affine in `ρ̇` (and in rate corrections) at a fixed `ρ`. The
//! final fit propagates exactly ([`SeedModel::sky_partials`]).

use fink_fat_orbit::ObserverState;
use nalgebra::{Matrix2x6, Matrix3, Matrix6x2, Vector3};
use outfit::{
    GAUSS_GRAV,
    kepler::{SolverType, propagate_universal_with_position_partials},
};

use crate::seeding::{
    sky::{Tangent, east_north},
    tracklet::Tracklet,
};

/// Gravitational parameter of the Sun, au³/day².
pub const GM_SUN: f64 = GAUSS_GRAV * GAUSS_GRAV;

/// Number of distances of the grid of [`rho_grid`].
const N_RHO_GRID: usize = 64;
/// Range rates per distance in [`SeedModel::band_nodes`].
pub const N_RHO_DOT: usize = 24;
/// Share of the half-width of the bound `ρ̇` interval kept inside its ends by
/// [`SeedModel::fg_rho`] and [`SeedModel::rho_dot_bound`]: a start on the
/// edge leaves a fit no room, its energy-raising steps being unbound.
const BOUND_SHRINK: f64 = 0.95;

/// The distance grid: 64 values log-spaced from 0.003 to 100 au.
pub fn rho_grid() -> Vec<f64> {
    let (lo, hi) = (0.003f64.ln(), 100f64.ln());
    (0..N_RHO_GRID)
        .map(|k| (lo + (hi - lo) * k as f64 / (N_RHO_GRID - 1) as f64).exp())
        .collect()
}

/// The orbits of a seed tracklet.
#[derive(Clone, Debug)]
pub struct SeedModel {
    /// Epoch of the seed's last detection, MJD (TT).
    pub t0: f64,
    /// Line of sight of the last detection.
    pub u: Vector3<f64>,
    /// Angular velocity of the line of sight, rad/day, as measured.
    pub w: Vector3<f64>,
    /// Observer state at `t0`.
    pub obs0: ObserverState,
    /// Local east at the last detection.
    pub east: Vector3<f64>,
    /// Local north at the last detection.
    pub north: Vector3<f64>,
    /// Tolerance (rad/day) on the measured rate for the bound domain: a `ρ`
    /// is admitted if a rate within this of `w` gives a bound orbit there.
    pub rate_tol: f64,
}

/// The quantities of the third-order Lagrange model that depend on `ρ` only
/// ([`SeedModel::fg_rho`]).
#[derive(Clone, Copy, Debug)]
pub struct FgRho {
    /// The distance, au.
    pub rho: f64,
    /// The interval of `ρ̇` giving a bound orbit, if any, shrunk by 5 %.
    pub bound: Option<(f64, f64)>,
    /// Initial heliocentric position.
    r0: Vector3<f64>,
    /// Initial velocity without its `ρ̇` term: `v_obs + ρ w`.
    a: Vector3<f64>,
    /// `μ / r³`.
    k: f64,
    /// `k (r₀·a) / r²` and `k (r₀·u) / r²`: the two parts of `k p`.
    ka: f64,
    ku: f64,
}

impl SeedModel {
    /// The orbits of `seed`, seen from `observer` (the observer's state at
    /// the seed's last detection), with a bound domain tolerant to
    /// `bound_sigma` times the seed's rate uncertainty.
    pub fn new(seed: &Tracklet, observer: ObserverState, bound_sigma: f64) -> Self {
        let last = &seed.kinematics.last;
        let (east, north) = east_north(last.ra, last.dec);
        Self {
            t0: last.epoch,
            u: last.direction,
            w: east * seed.kinematics.rate_ra + north * seed.kinematics.rate_dec,
            obs0: observer,
            east,
            north,
            rate_tol: bound_sigma * seed.kinematics.rate_sigma,
        }
    }

    /// Bound discriminant at `ρ` for the initial velocity `a` without its
    /// `ρ̇` term — `(ρ̇ + a·u)² < disc` is bound: `2μ/r − |a⊥|²`, the
    /// transverse velocity reduced by the rate tolerance `ρ · rate_tol`.
    #[inline]
    fn bound_disc(&self, rho: f64, r0: &Vector3<f64>, a: &Vector3<f64>) -> f64 {
        let au = a.dot(&self.u);
        let perp = (a.norm_squared() - au * au).max(0.0).sqrt();
        let perp = (perp - rho * self.rate_tol).max(0.0);
        2.0 * GM_SUN / r0.norm() - perp * perp
    }

    /// The same orbits with the sky rate corrected by `(d_ra, d_dec)`
    /// rad/day along east and north.
    pub fn with_rate_offset(&self, d_ra: f64, d_dec: f64) -> Self {
        let mut model = self.clone();
        model.w += self.east * d_ra + self.north * d_dec;
        model
    }

    /// Initial heliocentric state of `x = (log₁₀ ρ, ρ̇)`.
    #[inline]
    pub fn state(&self, x: [f64; 2]) -> (Vector3<f64>, Vector3<f64>) {
        let rho = 10f64.powf(x[0]);
        let r = self.obs0.position + self.u * rho;
        let v = self.obs0.velocity + self.w * rho + self.u * x[1];
        (r, v)
    }

    /// `∂(r, v)/∂(log₁₀ ρ, ρ̇)` of the initial state, 6 × 2.
    #[inline]
    pub fn state_jacobian(&self, x: [f64; 2]) -> Matrix6x2<f64> {
        let drho = 10f64.powf(x[0]) * std::f64::consts::LN_10;
        let mut j = Matrix6x2::zeros();
        j.fixed_view_mut::<3, 1>(0, 0).copy_from(&(self.u * drho));
        j.fixed_view_mut::<3, 1>(3, 0).copy_from(&(self.w * drho));
        j.fixed_view_mut::<3, 1>(3, 1).copy_from(&self.u);
        j
    }

    /// Tangent-plane offsets `(ξ, η)` (rad), in `plane`, of the orbit `x`
    /// at `t` seen from `observer`, with their derivatives with respect to
    /// the initial heliocentric state `(r, v)`, by an exact two-body
    /// propagation.
    ///
    /// `None` for an unbound or non-finite orbit, or a failed propagation.
    #[inline]
    pub fn sky_partials(
        &self,
        x: [f64; 2],
        t: f64,
        observer: &ObserverState,
        plane: &Tangent,
    ) -> Option<((f64, f64), Matrix2x6<f64>)> {
        let (r, v) = self.state(x);
        let energy = 0.5 * v.norm_squared() - GM_SUN / r.norm();
        if energy >= 0.0 || energy.is_nan() {
            return None;
        }
        let out =
            propagate_universal_with_position_partials(&r, &v, self.t0, t, SolverType::default())
                .ok()?;
        let l = out.propagation.r1 - observer.position;
        let depth = l.dot(&plane.u0);
        let (xi, eta) = (l.dot(&plane.east) / depth, l.dot(&plane.north) / depth);
        if !(xi.is_finite() && eta.is_finite()) {
            return None;
        }
        // Gnomonic projection: ∂ξ/∂l = (east − ξ u₀) / (l·u₀), same for η.
        let dxi = (plane.east - plane.u0 * xi) / depth;
        let deta = (plane.north - plane.u0 * eta) / depth;
        let partials = &out.position_partials;
        let jacobian =
            Matrix2x6::from_rows(&[(dxi.transpose() * partials), (deta.transpose() * partials)]);
        Some(((xi, eta), jacobian))
    }

    /// Tangent-plane offsets (rad) of the orbit `x` at `t` seen from
    /// `observer`, by an exact propagation; for the tests.
    #[cfg(test)]
    pub(crate) fn sky(
        &self,
        x: [f64; 2],
        t: f64,
        observer: &ObserverState,
        plane: &Tangent,
    ) -> Option<(f64, f64)> {
        let (r, v) = self.state(x);
        let energy = 0.5 * v.norm_squared() - GM_SUN / r.norm();
        if energy >= 0.0 || energy.is_nan() {
            return None;
        }
        let p = outfit::kepler::propagate_universal(&r, &v, self.t0, t, SolverType::default())
            .ok()?
            .r1;
        let (xi, eta) = plane.offsets(&(p - observer.position));
        (xi.is_finite() && eta.is_finite()).then_some((xi, eta))
    }

    /// Largest topocentric distance (au) at which some `ρ̇` gives an orbit
    /// bound to the Sun: the far edge of the admissible region. Past it, the
    /// apparent rate is too fast for any bound orbit. 1000 when bound up to
    /// 1000 au, 0 when bound nowhere from 0.001 au.
    pub fn rho_max(&self) -> f64 {
        const N: usize = 600;
        let disc = |rho: f64| {
            let r0 = self.obs0.position + self.u * rho;
            let a = self.obs0.velocity + self.w * rho;
            self.bound_disc(rho, &r0, &a)
        };
        // Scan down from 1000 au on a log grid, then bisect the last crossing.
        let at = |i: usize| 10f64.powf(-3.0 + 6.0 * i as f64 / N as f64);
        if disc(at(N)) > 0.0 {
            return 1e3;
        }
        let Some(i) = (0..N).rev().find(|&i| disc(at(i)) > 0.0) else {
            return 0.0;
        };
        let (mut lo, mut hi) = (at(i), at(i + 1));
        for _ in 0..40 {
            let mid = (lo * hi).sqrt();
            if disc(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The quantities of the third-order Lagrange model at `ρ`.
    #[inline]
    pub fn fg_rho(&self, rho: f64) -> FgRho {
        let r0 = self.obs0.position + self.u * rho;
        let a = self.obs0.velocity + self.w * rho;
        let r2 = r0.norm_squared();
        let k = GM_SUN / (r2 * r2.sqrt());
        let au = a.dot(&self.u);
        let disc = self.bound_disc(rho, &r0, &a);
        let half = disc.max(0.0).sqrt() * BOUND_SHRINK;
        FgRho {
            rho,
            bound: (disc > 0.0).then_some((-au - half, -au + half)),
            r0,
            a,
            k,
            ka: k * r0.dot(&a) / r2,
            ku: k * r0.dot(&self.u) / r2,
        }
    }

    /// Heliocentric position at `t₀ + dt` of the orbits of one `ρ`, as the
    /// line `P + ρ̇ Q`: no propagation.
    ///
    /// Lagrange series to third order in `dt`, with `s = μ/r³` and
    /// `p = r₀·v₀ / r²`: `f = 1 − s dt²/2 + s p dt³/2`, `g = dt − s dt³/6`,
    /// `r(t) = f r₀ + g v₀`. With `v₀ = a + ρ̇ u`, `p` is affine in `ρ̇` and
    /// `g` does not depend on it. The first neglected terms are in `dt⁴`.
    #[inline]
    pub fn fg_line(&self, c: &FgRho, dt: f64) -> (Vector3<f64>, Vector3<f64>) {
        let (dt2, dt3) = (dt * dt, dt * dt * dt);
        let g = dt - c.k * dt3 / 6.0;
        let f0 = 1.0 - 0.5 * c.k * dt2 + 0.5 * c.ka * dt3;
        (c.r0 * f0 + c.a * g, c.r0 * (0.5 * c.ku * dt3) + self.u * g)
    }

    /// The bound `ρ̇` interval at `c.rho` when the initial velocity gets `dv`
    /// on top of `v_obs + ρ w`, shrunk as in [`SeedModel::fg_rho`] (without
    /// the rate tolerance: the fit is strictly bound).
    #[inline]
    pub fn rho_dot_bound(&self, c: &FgRho, dv: &Vector3<f64>) -> Option<(f64, f64)> {
        let a = c.a + dv;
        let au = a.dot(&self.u);
        let disc = au * au - a.norm_squared() + 2.0 * GM_SUN / c.r0.norm();
        let half = disc.max(0.0).sqrt() * BOUND_SHRINK;
        (disc > 0.0).then_some((-au - half, -au + half))
    }

    /// Heliocentric position at `t₀ + dt` of the orbits of one `ρ`, as
    /// `P + Q y` with `y = (ρ̇, δrate_east, δrate_north)` (rate offsets in
    /// rad/day, as in [`SeedModel::with_rate_offset`]): no propagation.
    ///
    /// Same model as [`SeedModel::fg_line`], with `v₀ = a + M y` and
    /// `M = [u, ρ east, ρ north]`; `f` depends on `y` only through `r₀·v₀`,
    /// affine in `y`.
    #[inline]
    pub fn fg_affine(&self, c: &FgRho, dt: f64) -> (Vector3<f64>, Matrix3<f64>) {
        let m = Matrix3::from_columns(&[self.u, self.east * c.rho, self.north * c.rho]);
        let (dt2, dt3) = (dt * dt, dt * dt * dt);
        let g = dt - c.k * dt3 / 6.0;
        let f0 = 1.0 - 0.5 * c.k * dt2 + 0.5 * c.ka * dt3;
        let sp = 0.5 * c.k * dt3 / c.r0.norm_squared();
        let q = c.r0 * (c.r0.transpose() * m) * sp + m * g;
        (c.r0 * f0 + c.a * g, q)
    }

    /// The bound orbits of the band `[rho_lo, rho_hi)` au on the grid: the
    /// distances of [`rho_grid`] in the band, [`N_RHO_DOT`] range rates
    /// evenly inside the bound interval of each.
    pub fn band_nodes(&self, rho_lo: f64, rho_hi: f64) -> Vec<[f64; 2]> {
        let mut nodes = Vec::new();
        for rho in rho_grid()
            .into_iter()
            .filter(|r| (rho_lo..rho_hi).contains(r))
        {
            let r = self.obs0.position + self.u * rho;
            let a = self.obs0.velocity + self.w * rho;
            let au = a.dot(&self.u);
            let disc = self.bound_disc(rho, &r, &a);
            if disc <= 0.0 {
                continue;
            }
            let root = disc.sqrt();
            for k in 0..N_RHO_DOT {
                let frac = (k as f64 + 0.5) / N_RHO_DOT as f64;
                nodes.push([rho.log10(), -au - root + 2.0 * root * frac]);
            }
        }
        nodes
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::seeding::sky::{ARCSEC, radec, unit};

    /// A main-belt-like seed direction and rate, seen from `obs0`.
    pub(crate) fn model_with(obs0: ObserverState) -> SeedModel {
        let (ra, dec) = (174f64.to_radians(), 2f64.to_radians());
        let (east, north) = east_north(ra, dec);
        SeedModel {
            t0: 61000.0,
            u: unit(ra, dec),
            w: east * (-0.004) + north * 0.0007,
            obs0,
            east,
            north,
            rate_tol: 0.0,
        }
    }

    /// The seed at opposition: the observer between the Sun and the seed,
    /// moving at about 1°/day.
    pub(crate) fn model() -> SeedModel {
        let (ra, dec) = (174f64.to_radians(), 2f64.to_radians());
        let (east, _) = east_north(ra, dec);
        model_with(ObserverState {
            position: unit(ra, dec) * 0.99,
            velocity: east * 0.0172,
        })
    }

    /// The third-order Lagrange line against the exact two-body propagation,
    /// over the 1–5 au band and 15 days: within 10″.
    #[test]
    fn fg_line_is_accurate_over_the_window() {
        let m = model();
        let observer_at = |dt: f64| {
            let p = m.obs0.position;
            let a = dt * 0.0172;
            ObserverState {
                position: Vector3::new(
                    p.x * a.cos() - p.y * a.sin(),
                    p.x * a.sin() + p.y * a.cos(),
                    p.z,
                ),
                velocity: Vector3::zeros(),
            }
        };
        let mut worst = 0.0f64;
        for dt in [1.0, 5.0, 10.0, 15.0] {
            let observer = observer_at(dt);
            for x in m.band_nodes(1.0, 5.0) {
                let (r, v) = m.state(x);
                let exact = outfit::kepler::propagate_universal(
                    &r,
                    &v,
                    m.t0,
                    m.t0 + dt,
                    SolverType::default(),
                )
                .unwrap()
                .r1 - observer.position;
                let (p, q) = m.fg_line(&m.fg_rho(10f64.powf(x[0])), dt);
                let approx = p + q * x[1] - observer.position;
                let err = exact.normalize().cross(&approx.normalize()).norm() / ARCSEC;
                worst = worst.max(err);
            }
        }
        assert!(worst < 10.0, "{worst}″");
    }

    /// The analytic sky Jacobian matches central differences.
    #[test]
    fn analytic_sky_jacobian_matches_central_differences() {
        let (ra, dec) = (174f64.to_radians(), 2f64.to_radians());
        let m = model_with(ObserverState {
            position: -unit(ra, dec) * 0.99,
            velocity: Vector3::new(0.004, -0.016, 0.0003),
        });
        let x = [0.2, 0.002];
        let observer = ObserverState {
            position: -unit(3.0, 0.03) * 0.99,
            velocity: Vector3::zeros(),
        };
        for dt in [-0.02, 1.0, 8.0, 15.0] {
            let t = m.t0 + dt;
            let (r, v) = m.state(x);
            let p = outfit::kepler::propagate_universal(&r, &v, m.t0, t, SolverType::default())
                .unwrap()
                .r1
                - observer.position;
            let (ra, dec) = radec(&p);
            let plane = Tangent::new(ra + 1e-4, dec - 2e-4);
            let ((xi, eta), s) = m.sky_partials(x, t, &observer, &plane).unwrap();
            let (xi0, eta0) = m.sky(x, t, &observer, &plane).unwrap();
            assert!((xi - xi0).abs() < 1e-15 && (eta - eta0).abs() < 1e-15);
            let analytic = s * m.state_jacobian(x);
            let h = [1e-5, 1e-6];
            for k in 0..2 {
                let (mut xp, mut xm) = (x, x);
                xp[k] += h[k];
                xm[k] -= h[k];
                let (ap, bp) = m.sky(xp, t, &observer, &plane).unwrap();
                let (am, bm) = m.sky(xm, t, &observer, &plane).unwrap();
                let scale = analytic.column(k).norm();
                for (i, fd) in [(ap - am) / (2.0 * h[k]), (bp - bm) / (2.0 * h[k])]
                    .into_iter()
                    .enumerate()
                {
                    let a = analytic[(i, k)];
                    assert!(
                        (a - fd).abs() <= 1e-6 * scale + 1e-9 * ARCSEC,
                        "dt {dt} column {k} row {i}: analytic {a:e}, differences {fd:e}"
                    );
                }
            }
        }
    }

    /// The nodes are bound, and `rho_max` bounds the admissible region.
    #[test]
    fn nodes_are_bound_and_within_rho_max() {
        let m = model();
        let rho_max = m.rho_max();
        assert!(rho_max > 1.0 && rho_max < 1e3, "{rho_max}");
        let nodes = m.band_nodes(0.003, 100.0);
        assert!(!nodes.is_empty());
        for x in nodes {
            let (r, v) = m.state(x);
            assert!(0.5 * v.norm_squared() - GM_SUN / r.norm() < 0.0);
            assert!(10f64.powf(x[0]) <= rho_max * (1.0 + 1e-9));
        }
    }
}
