//! The disk: the candidates whose first detection may lie in the corridor
//! of a band.
//!
//! The image of the band's orbits at the night's reference epoch `t_ref` is
//! drawn from the nodes of the band ([`SeedModel::band_nodes`]) by the
//! Lagrange model; the disk is the smallest one around their median that
//! contains them all, plus a margin and the drift of the seed's rate noise
//! over the delay. A candidate is kept if its first detection, at its own
//! epoch, is in the disk widened by 1.5 times the seed's rate over its
//! distance to `t_ref`: the corridor moves at about the seed's rate within
//! the night.

use fink_fat_orbit::ObserverState;
use nalgebra::Vector3;

use crate::seeding::{
    inter_night::{night_index::NightIndex, seed_model::SeedModel},
    sky::{Tangent, median, radec},
    tracklet::Tracklet,
};

/// Widening of the disk per unit of the seed's rate and of time from
/// `t_ref`.
const RATE_WIDENING: f64 = 1.5;

/// A disk on the sky at the night's reference epoch.
#[derive(Clone, Copy, Debug)]
pub struct Disk {
    /// Centre, and the tangent plane there.
    pub centre: Tangent,
    /// Radius, rad.
    pub radius: f64,
}

impl Disk {
    /// The disk of the band's `nodes` at `t_ref`, seen from `observer_ref`.
    ///
    /// # Arguments
    ///
    /// - `model`, `nodes` — the seed's orbits and the band's nodes (not
    ///   empty).
    /// - `t_ref`, `observer_ref` — the night's reference epoch and the
    ///   observer's state then.
    /// - `margin` — margin, rad.
    /// - `noise` — position noise of the seed's ends, rad: the disk grows by
    ///   `noise / span` (the rate noise) times `|t_ref − t₀|`.
    /// - `seed_span` — the seed's span, days.
    pub fn of_band(
        model: &SeedModel,
        nodes: &[[f64; 2]],
        t_ref: f64,
        observer_ref: &ObserverState,
        margin: f64,
        noise: f64,
        seed_span: f64,
    ) -> Self {
        let dt = t_ref - model.t0;
        let directions: Vec<Vector3<f64>> = nodes
            .iter()
            .map(|x| {
                let (p, q) = model.fg_line(&model.fg_rho(10f64.powf(x[0])), dt);
                (p + q * x[1] - observer_ref.position).normalize()
            })
            .collect();
        let (mut ras, decs): (Vec<f64>, Vec<f64>) = directions.iter().map(radec).unzip();
        // Unwrap the right ascensions around the first node, so that an
        // image across RA = 0 gets the right median.
        let ra_ref = ras.first().copied().unwrap_or(0.0);
        for ra in &mut ras {
            *ra = ra_ref + (*ra - ra_ref + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
        }
        let centre = Tangent::new(
            median(&ras).rem_euclid(std::f64::consts::TAU),
            median(&decs),
        );
        let extent = directions
            .iter()
            .map(|d| {
                let (xi, eta) = centre.offsets(d);
                xi.hypot(eta)
            })
            .fold(0.0, f64::max);
        Self {
            centre,
            radius: extent + margin + noise / seed_span * dt.abs(),
        }
    }

    /// The ranks of the night's tracklets whose first detection is in the
    /// disk widened by 1.5 times `seed_rate` (rad/day) times its distance
    /// to `t_ref`, in the index's order.
    pub fn candidates(
        &self,
        index: &NightIndex,
        tracklets: &[Tracklet],
        seed_rate: f64,
    ) -> Vec<u32> {
        let widening = RATE_WIDENING * seed_rate;
        let t_ref = index.t_ref();
        index.query(
            &self.centre.u0,
            self.radius + widening * index.max_dt(),
            |k| {
                let first = &tracklets[k as usize].kinematics.first;
                let (xi, eta) = self.centre.offsets(&first.direction);
                xi.hypot(eta) <= self.radius + widening * (first.epoch - t_ref).abs()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seeding::{
        inter_night::seed_model::tests::model,
        sky::{ARCMIN, ARCSEC},
    };

    /// Every node's direction is inside the disk, with the margin.
    #[test]
    fn the_disk_contains_the_nodes() {
        let m = model();
        let nodes = m.band_nodes(1.0, 5.0);
        let observer = m.obs0;
        let t_ref = m.t0 + 4.0;
        let disk = Disk::of_band(
            &m,
            &nodes,
            t_ref,
            &observer,
            0.5 * ARCMIN,
            0.3 * ARCSEC,
            0.02,
        );
        for x in &nodes {
            let (p, q) = m.fg_line(&m.fg_rho(10f64.powf(x[0])), 4.0);
            let d = p + q * x[1] - observer.position;
            let (xi, eta) = disk.centre.offsets(&d);
            assert!(xi.hypot(eta) + 0.5 * ARCMIN <= disk.radius + 1e-12);
        }
    }
}
