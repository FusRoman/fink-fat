//! The corridor: how close the orbits of a band come to a candidate.
//!
//! At the epoch of the candidate's first detection, each distance `ρ` of the
//! band gives a line of sky positions, affine in `ρ̇`
//! ([`SeedModel::fg_line`]); in the tangent plane of the detection, the
//! closest point of that line is found in closed form, with `ρ̇` held in
//! its bound interval. The band's closest approach to the detection is then
//! a one-dimensional search over `log₁₀ ρ`: a scan, refined at every sign
//! change of the cross distance (the line passes over the detection) by
//! regula falsi, and taken at the local minima of the miss elsewhere (a
//! clamped `ρ̇`, a double root, a root just outside the band).
//!
//! No propagation is done: the third-order Lagrange model is within a few
//! arcseconds over fifteen nights, well inside the gate.

use fink_fat_orbit::ObserverState;

use crate::seeding::{
    inter_night::seed_model::{FgRho, SeedModel},
    sky::{ARCSEC, Tangent},
};

/// Values of `log₁₀ ρ` scanned over a band.
pub const N_SCAN: usize = 32;
/// Regula-falsi iterations per root.
const ROOT_ITERS: usize = 40;
/// A root closer than this to the detection (rad) ends its refinement.
const ROOT_TOLERANCE: f64 = 1e-4 * ARCSEC;

/// The scan of a band: the Lagrange model at [`N_SCAN`] distances evenly
/// spaced in `log₁₀ ρ`, both ends included.
pub fn scan(model: &SeedModel, (rho_lo, rho_hi): (f64, f64)) -> Vec<FgRho> {
    let (lo, hi) = (rho_lo.log10(), rho_hi.log10());
    (0..N_SCAN)
        .map(|k| model.fg_rho(10f64.powf(lo + (hi - lo) * k as f64 / (N_SCAN - 1) as f64)))
        .collect()
}

/// The closest point of one distance's line to the detection.
#[derive(Clone, Copy, Debug)]
struct CorridorPoint {
    /// Signed distance of the detection to the line (rad), `ρ̇` free: its
    /// sign changes where the line passes over the detection.
    cross: f64,
    /// Whether the bound interval moved `ρ̇` from the free closest point.
    clamped: bool,
    /// Distance of the closest point to the detection, rad.
    miss: f64,
}

/// The closest point of the line of `c` at `t₀ + dt` to the tangent point
/// of `plane`, seen from `observer`; `None` if `c` has no bound orbit or the
/// line is degenerate or behind the observer.
fn corridor_at(
    model: &SeedModel,
    c: &FgRho,
    dt: f64,
    observer: &ObserverState,
    plane: &Tangent,
) -> Option<CorridorPoint> {
    let (lo, hi) = c.bound?;
    let (p, q) = model.fg_line(c, dt);
    let p = p - observer.position;
    let (pe, pn, pu) = (p.dot(&plane.east), p.dot(&plane.north), p.dot(&plane.u0));
    let (qe, qn, qu) = (q.dot(&plane.east), q.dot(&plane.north), q.dot(&plane.u0));
    let q2 = qe * qe + qn * qn;
    let free = -(pe * qe + pn * qn) / q2;
    let rho_dot = free.clamp(lo, hi);
    let depth = pu + rho_dot * qu;
    let (e, n) = (pe + rho_dot * qe, pn + rho_dot * qn);
    let point = CorridorPoint {
        cross: (pe * qn - pn * qe) / q2.sqrt() / depth,
        clamped: rho_dot != free,
        miss: e.hypot(n) / depth,
    };
    (q2 > 0.0 && depth > 0.0 && point.miss.is_finite() && point.cross.is_finite()).then_some(point)
}

/// Closest approach (rad) of the orbits of the band to a detection.
///
/// # Arguments
///
/// - `model` — the seed's orbits.
/// - `scan` — the band's [`scan`].
/// - `epoch` — the detection's epoch, MJD (TT).
/// - `observer` — the observer's state then.
/// - `plane` — the tangent plane at the detection.
///
/// # Returns
///
/// The smallest miss over the roots and local minima of the scan; infinite
/// when no distance of the band has a bound orbit.
pub fn closest_approach(
    model: &SeedModel,
    scan: &[FgRho],
    epoch: f64,
    observer: &ObserverState,
    plane: &Tangent,
) -> f64 {
    let dt = epoch - model.t0;
    let at = |log_rho: f64| {
        corridor_at(
            model,
            &model.fg_rho(10f64.powf(log_rho)),
            dt,
            observer,
            plane,
        )
    };
    let values: Vec<Option<CorridorPoint>> = scan
        .iter()
        .map(|c| corridor_at(model, c, dt, observer, plane))
        .collect();
    let log_rho: Vec<f64> = scan.iter().map(|c| c.rho.log10()).collect();
    let mut closest = f64::INFINITY;
    let mut root_near = vec![false; scan.len()];
    for k in 0..scan.len().saturating_sub(1) {
        let (Some(va), Some(vb)) = (values[k], values[k + 1]) else {
            continue;
        };
        if va.clamped || vb.clamped || va.cross.signum() == vb.cross.signum() {
            continue;
        }
        root_near[k] = true;
        root_near[k + 1] = true;
        // Illinois regula falsi on log₁₀ ρ, keeping the best miss seen.
        let (mut a, mut b) = (log_rho[k], log_rho[k + 1]);
        let (mut fa, mut fb) = (va.cross, vb.cross);
        let mut best = va.miss.min(vb.miss);
        let mut side = 0;
        for _ in 0..ROOT_ITERS {
            if best < ROOT_TOLERANCE {
                break;
            }
            let m = (a * fb - b * fa) / (fb - fa);
            let Some(v) = at(m) else { break };
            best = best.min(v.miss);
            if v.cross.signum() == fb.signum() {
                (b, fb) = (m, v.cross);
                if side == -1 {
                    fa *= 0.5;
                }
                side = -1;
            } else {
                (a, fa) = (m, v.cross);
                if side == 1 {
                    fb *= 0.5;
                }
                side = 1;
            }
        }
        closest = closest.min(best);
    }
    let miss = |k: usize| values[k].map_or(f64::INFINITY, |v| v.miss);
    for k in (0..scan.len()).filter(|&k| !root_near[k]) {
        let Some(v) = values[k] else { continue };
        let left = if k > 0 { miss(k - 1) } else { f64::INFINITY };
        let right = if k + 1 < scan.len() {
            miss(k + 1)
        } else {
            f64::INFINITY
        };
        if v.miss <= left && v.miss <= right {
            closest = closest.min(v.miss);
        }
    }
    closest
}

#[cfg(test)]
mod tests {
    use outfit::kepler::{SolverType, propagate_universal};

    use super::*;
    use crate::seeding::{
        inter_night::seed_model::tests::model,
        sky::{ARCMIN, radec},
    };

    /// The detection of an orbit of the band is within a few arcseconds of
    /// the corridor; a detection 1° north of it is far from it (the image
    /// of the band is about a line along the parallax).
    #[test]
    fn an_orbit_of_the_band_is_in_its_corridor() {
        let m = model();
        let band = (1.0, 5.0);
        let scan = scan(&m, band);
        let nodes = m.band_nodes(band.0, band.1);
        let x = nodes[nodes.len() / 2];
        let observer = ObserverState {
            position: m.obs0.position + m.obs0.velocity * 6.0,
            velocity: m.obs0.velocity,
        };
        let (r, v) = m.state(x);
        let p = propagate_universal(&r, &v, m.t0, m.t0 + 6.0, SolverType::default())
            .unwrap()
            .r1
            - observer.position;
        let (ra, dec) = radec(&p);
        let near = closest_approach(&m, &scan, m.t0 + 6.0, &observer, &Tangent::new(ra, dec));
        assert!(near < 10.0 * ARCSEC, "{}″", near / ARCSEC);
        let far = closest_approach(
            &m,
            &scan,
            m.t0 + 6.0,
            &observer,
            &Tangent::new(ra, dec + 1f64.to_radians()),
        );
        assert!(far > 10.0 * ARCMIN, "{}′", far / ARCMIN);
    }
}
