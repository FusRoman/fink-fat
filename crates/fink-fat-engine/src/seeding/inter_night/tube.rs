//! The tube: the candidates near the image of the band, instead of the disk.
//!
//! At short delays and small distances (the near-Earth band), the disk that
//! contains the band's corridor covers tens of degrees, often the whole sky,
//! while the corridor itself — the image of the `(ρ, ρ̇)` region at the
//! target epoch — is a thin surface.
//!
//! The tube is a mask of sky cells covering every point within a radius of
//! the image of the band at the night's reference epoch `t_ref`, from the
//! third-order Lagrange model ([`SeedModel::fg_line`]). The image is tiled by
//! a quadtree over `(log₁₀ ρ, fraction of the bound ρ̇ interval)`: a tile is
//! split until its image is smaller than a leaf, then marked with the radius
//! plus its own extent. The leaf grows by one cell per day of delay: the
//! image grows about linearly with the delay, so the number of leaves stays
//! about constant.
//!
//! A candidate is tested at `t_ref` too: its first detection moved by its own
//! measured rate over `t_ref − t₁` (as PUMALINK, Tonry 2023), so that one set
//! of cells serves the whole night ([`night_cells`]).

use std::{cell::RefCell, sync::OnceLock};

use fink_fat_orbit::ObserverState;
use nalgebra::Vector3;

use crate::seeding::{
    inter_night::seed_model::SeedModel,
    sky::{Tangent, radec},
    tracklet::Tracklet,
};

/// Cell size of the mask (rad): 0.1°, about the corridor gate.
const CELL: f64 = 0.1 * std::f64::consts::PI / 180.0;
/// Quadtree: initial tiles in `log₁₀ ρ` and in `ρ̇`, and depth limit.
const N_RHO0: usize = 32;
const N_RD0: usize = 4;
const MAX_DEPTH: u32 = 24;
/// Leaves past which a tiling is given up (then retried coarser).
const LEAF_BUDGET: u64 = 200_000;
/// Coarsest leaf (rad) tried before giving up for the disk.
const MAX_RETRY_LEAF: f64 = 8.0 * std::f64::consts::PI / 180.0;
/// Widest image (rad) of a tile at the depth limit before giving up.
const MAX_LEAF: f64 = 2.0 * std::f64::consts::PI / 180.0;
/// The leaf is `CELL · max(1, delay / this)`, delay in days.
const TUBE_LEAF_GROWTH_DAYS: f64 = 1.0;
/// Earth's equatorial radius (au), for the diurnal parallax margin.
const R_EARTH_AU: f64 = 6378.137 / 149_597_870.7;

/// The cells of the mask: rows of constant declination height `CELL`, each
/// cut into equal right-ascension cells about `CELL` wide.
struct SkyGrid {
    /// Cells per row.
    n_ra: Vec<u32>,
    /// Identifier of the first cell of each row.
    row_offset: Vec<u32>,
    /// Number of cells.
    total: u32,
}

impl SkyGrid {
    /// The grid, built once.
    fn get() -> &'static Self {
        static GRID: OnceLock<SkyGrid> = OnceLock::new();
        GRID.get_or_init(|| {
            let rows = (std::f64::consts::PI / CELL).ceil() as usize;
            let mut n_ra = Vec::with_capacity(rows);
            let mut row_offset = Vec::with_capacity(rows);
            let mut total = 0u32;
            for r in 0..rows {
                let dec = -std::f64::consts::FRAC_PI_2 + (r as f64 + 0.5) * CELL;
                let n = ((std::f64::consts::TAU * dec.cos() / CELL).floor() as u32).max(1);
                row_offset.push(total);
                n_ra.push(n);
                total += n;
            }
            Self {
                n_ra,
                row_offset,
                total,
            }
        })
    }

    #[inline]
    fn row(&self, dec: f64) -> usize {
        (((dec + std::f64::consts::FRAC_PI_2) / CELL)
            .floor()
            .max(0.0) as usize)
            .min(self.n_ra.len() - 1)
    }

    #[inline]
    fn column(&self, row: usize, ra: f64) -> u32 {
        let n = self.n_ra[row];
        ((ra.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU * n as f64) as u32)
            .min(n - 1)
    }

    /// The cell of the direction `u`.
    #[inline]
    fn cell(&self, u: &Vector3<f64>) -> u32 {
        let (ra, dec) = radec(u);
        let row = self.row(dec);
        self.row_offset[row] + self.column(row, ra)
    }
}

/// A set of cells of the [`SkyGrid`], as bits.
struct SkyMask {
    bits: Vec<u64>,
    /// Words set since the last [`SkyMask::clear`].
    touched: Vec<u32>,
}

impl SkyMask {
    fn new() -> Self {
        Self {
            bits: vec![0; (SkyGrid::get().total as usize).div_ceil(64)],
            touched: Vec::new(),
        }
    }

    #[inline]
    fn set(&mut self, id: u32) {
        let word = (id / 64) as usize;
        if self.bits[word] == 0 {
            self.touched.push(word as u32);
        }
        self.bits[word] |= 1 << (id % 64);
    }

    /// Mark every cell that may hold a point within `radius` (rad) of `u`.
    fn mark(&mut self, u: &Vector3<f64>, radius: f64) {
        let grid = SkyGrid::get();
        let (ra, dec) = radec(u);
        for row in grid.row(dec - radius)..=grid.row(dec + radius) {
            let lo = -std::f64::consts::FRAC_PI_2 + row as f64 * CELL;
            // Largest |dec| of the row, where a cell is narrowest.
            let far = lo.abs().max((lo + CELL).abs());
            let n = grid.n_ra[row];
            let offset = grid.row_offset[row];
            let cos_far = far.cos();
            let half = if far + radius >= std::f64::consts::FRAC_PI_2 || radius >= cos_far {
                std::f64::consts::PI
            } else {
                (radius.sin() / cos_far).asin()
            };
            if half >= std::f64::consts::PI || n <= 3 {
                for c in 0..n {
                    self.set(offset + c);
                }
                continue;
            }
            let width = std::f64::consts::TAU / n as f64;
            let c_lo = ((ra - half) / width).floor() as i64;
            let c_hi = ((ra + half) / width).floor() as i64;
            for c in c_lo..=c_hi.min(c_lo + n as i64 - 1) {
                self.set(offset + c.rem_euclid(n as i64) as u32);
            }
        }
    }

    /// Whether the cell of `u` is marked.
    #[cfg(test)]
    fn contains(&self, u: &Vector3<f64>) -> bool {
        let id = SkyGrid::get().cell(u);
        self.bits[(id / 64) as usize] >> (id % 64) & 1 == 1
    }

    /// The entries of `cells` (sorted by cell) in a marked cell: their
    /// second field, in cell order.
    fn collect(&mut self, cells: &[(u32, u32)]) -> Vec<u32> {
        self.touched.sort_unstable();
        let mut out = Vec::new();
        let mut at = 0;
        for &word in &self.touched {
            let mut bits = self.bits[word as usize];
            while bits != 0 {
                let id = word * 64 + bits.trailing_zeros();
                bits &= bits - 1;
                at += cells[at..].partition_point(|e| e.0 < id);
                while at < cells.len() && cells[at].0 == id {
                    out.push(cells[at].1);
                    at += 1;
                }
                if at == cells.len() {
                    return out;
                }
            }
        }
        out
    }

    fn clear(&mut self) {
        for &word in &self.touched {
            self.bits[word as usize] = 0;
        }
        self.touched.clear();
    }
}

thread_local! {
    /// One mask per thread, cleared after each query (about 0.5 MB).
    static MASK: RefCell<SkyMask> = RefCell::new(SkyMask::new());
}

/// Direction at `t_ref` of `(log₁₀ ρ, fraction of the bound ρ̇ interval)`;
/// `None` if unbound, or if the orbit is then closer than `floor` (au) to
/// the observer: near a close approach the direction sweeps the whole sky
/// for a tiny part of the band.
#[inline]
fn image(
    model: &SeedModel,
    log_rho: f64,
    fraction: f64,
    dt: f64,
    observer: &ObserverState,
    floor: f64,
) -> Option<Vector3<f64>> {
    let c = model.fg_rho(10f64.powf(log_rho));
    let (lo, hi) = c.bound?;
    let (p, q) = model.fg_line(&c, dt);
    let d = p + q * (lo + fraction * (hi - lo)) - observer.position;
    let n = d.norm();
    (n > floor && n.is_finite()).then(|| d / n)
}

/// Why a tiling stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TilingFailure {
    /// A tile at the depth limit was still wider than [`MAX_LEAF`].
    WideLeaf,
    /// More than [`LEAF_BUDGET`] leaves.
    Budget,
}

/// Tile the image of the band `(lo, hi)` (`log₁₀ ρ`) into `mask`: binary
/// splits of `(log₁₀ ρ, ρ̇ fraction)` tiles along the side whose image is
/// longer, until a tile's image fits in a leaf.
///
/// # Returns
///
/// The number of leaves, or why the image covers too much sky for a tube to
/// beat the disk.
fn tile_band(
    model: &SeedModel,
    mask: &mut SkyMask,
    (lo, hi): (f64, f64),
    dt: f64,
    observer: &ObserverState,
    radius: f64,
    leaf: f64,
) -> Result<u64, TilingFailure> {
    let floor = 0.5 * 10f64.powf(lo);
    let img = |r: f64, f: f64| image(model, r, f, dt, observer, floor);
    let mut leaves = 0u64;
    let mut stack: Vec<(f64, f64, f64, f64, u32)> = (0..N_RHO0)
        .flat_map(|i| {
            let r0 = lo + (hi - lo) * i as f64 / N_RHO0 as f64;
            let r1 = lo + (hi - lo) * (i + 1) as f64 / N_RHO0 as f64;
            (0..N_RD0).map(move |j| {
                (
                    r0,
                    r1,
                    j as f64 / N_RD0 as f64,
                    (j + 1) as f64 / N_RD0 as f64,
                    0,
                )
            })
        })
        .collect();
    while let Some((r0, r1, f0, f1, depth)) = stack.pop() {
        let (rm, fm) = (0.5 * (r0 + r1), 0.5 * (f0 + f1));
        let points = [
            img(rm, fm),
            img(r0, fm),
            img(r1, fm),
            img(rm, f0),
            img(rm, f1),
        ];
        let Some(centre) = points.iter().flatten().next().copied() else {
            // No bound orbit here (the bound interval exists or not for a
            // whole ρ): split along ρ only, down to a thousandth of a dex.
            if r1 - r0 >= 1e-3 && depth < MAX_DEPTH {
                stack.push((r0, rm, f0, f1, depth + 1));
                stack.push((rm, r1, f0, f1, depth + 1));
            }
            continue;
        };
        let length = |a: &Option<Vector3<f64>>, b: &Option<Vector3<f64>>| match (a, b) {
            (Some(a), Some(b)) => (a - b).norm(),
            _ => f64::INFINITY,
        };
        let (along_rho, along_rho_dot) = (
            length(&points[1], &points[2]),
            length(&points[3], &points[4]),
        );
        let extent = points
            .iter()
            .flatten()
            .map(|k| (k - centre).norm())
            .fold(0.0, f64::max);
        if extent <= leaf {
            leaves += 1;
            mask.mark(&centre, radius + extent + 0.5 * CELL);
        } else if depth >= MAX_DEPTH {
            if extent > MAX_LEAF.max(leaf) {
                return Err(TilingFailure::WideLeaf);
            }
            leaves += 1;
            mask.mark(&centre, radius + extent);
        } else if if along_rho.is_finite() && along_rho_dot.is_finite() {
            along_rho >= along_rho_dot
        } else {
            // An end of an axis is unbound or past the floor: alternate.
            depth % 2 == 0
        } {
            stack.push((r0, rm, f0, f1, depth + 1));
            stack.push((rm, r1, f0, f1, depth + 1));
        } else {
            stack.push((r0, r1, f0, fm, depth + 1));
            stack.push((r0, r1, fm, f1, depth + 1));
        }
        if leaves > LEAF_BUDGET {
            return Err(TilingFailure::Budget);
        }
    }
    Ok(leaves)
}

/// The cell of each tracklet of a night at `t_ref`, its first detection
/// moved there by its own rate: `(cell, rank)`, sorted.
pub fn night_cells(tracklets: &[Tracklet], t_ref: f64) -> Vec<(u32, u32)> {
    let grid = SkyGrid::get();
    let mut cells: Vec<(u32, u32)> = tracklets
        .iter()
        .enumerate()
        .map(|(k, t)| {
            let first = &t.kinematics.first;
            let dt = t_ref - first.epoch;
            let u = Tangent::new(first.ra, first.dec)
                .direction(t.kinematics.rate_ra * dt, t.kinematics.rate_dec * dt);
            (grid.cell(&u), k as u32)
        })
        .collect();
    cells.sort_unstable();
    cells
}

/// What one tube query did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TubeOutcome {
    /// Leaves marked by the last tiling.
    pub leaves: u64,
    /// Tilings started again with coarser leaves.
    pub retries: u64,
}

/// The candidates (ranks) in the tube of `radius` (rad, the
/// [`motion_margin`] included) around the image of the band `(rho_lo,
/// rho_hi)` au at `t_ref`, among the night's [`night_cells`].
///
/// # Returns
///
/// The ranks in cell order, or `None` when the image covers too much sky:
/// the caller keeps the disk then.
pub fn query(
    model: &SeedModel,
    (rho_lo, rho_hi): (f64, f64),
    t_ref: f64,
    observer_ref: &ObserverState,
    radius: f64,
    cells: &[(u32, u32)],
) -> (Option<Vec<u32>>, TubeOutcome) {
    MASK.with(|mask| {
        let mut mask = mask.borrow_mut();
        let mut outcome = TubeOutcome::default();
        let band = (rho_lo.log10(), rho_hi.log10());
        let dt = t_ref - model.t0;
        let mut leaf = CELL * (dt.abs() / TUBE_LEAF_GROWTH_DAYS).max(1.0);
        let tiled = loop {
            match tile_band(model, &mut mask, band, dt, observer_ref, radius, leaf) {
                Ok(leaves) => {
                    outcome.leaves = leaves;
                    break true;
                }
                Err(_) if 2.0 * leaf <= MAX_RETRY_LEAF => {
                    mask.clear();
                    leaf *= 2.0;
                    outcome.retries += 1;
                }
                Err(_) => break false,
            }
        };
        let kept = tiled.then(|| mask.collect(cells));
        mask.clear();
        (kept, outcome)
    })
}

/// Margin (rad) for moving a candidate linearly by its own rate over up to
/// `max_dt` days: the rate noise (`noise` rad over the shortest tracklet
/// span `min_span` days) and the diurnal parallax at `rho_lo` au, whose
/// apparent acceleration a linear move misses.
pub fn motion_margin(rho_lo: f64, max_dt: f64, noise: f64, min_span: f64) -> f64 {
    let rotation = std::f64::consts::TAU * max_dt;
    noise / min_span * max_dt + R_EARTH_AU / rho_lo * (0.5 * rotation * rotation).min(2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seeding::{
        inter_night::seed_model::tests::model,
        sky::{ARCSEC, unit},
    };

    #[test]
    fn mask_marks_a_disk() {
        let mut mask = SkyMask::new();
        for &(ra, dec) in &[(1.0, 0.2), (3.0, -1.5), (0.001, 1.55), (6.27, 0.0)] {
            let centre = unit(ra, dec);
            let radius = 0.5f64.to_radians();
            mask.mark(&centre, radius);
            for k in 0..64 {
                let a = std::f64::consts::TAU * k as f64 / 64.0;
                let p = Tangent::new(ra, dec)
                    .direction(0.99 * radius * a.cos(), 0.99 * radius * a.sin());
                assert!(mask.contains(&p), "({ra}, {dec}) angle {a}");
            }
            assert!(!mask.contains(&unit(ra + 0.5, 0.5 * dec)));
            mask.clear();
            assert!(mask.bits.iter().all(|&w| w == 0));
        }
    }

    /// Every image point of the band, at a few delays, falls in the tube.
    #[test]
    fn the_tube_contains_the_image_of_the_band() {
        let m = model();
        let band: (f64, f64) = (0.05, 1.0);
        for dt in [1.0, 3.0, 8.0] {
            let observer = m.obs0;
            let mut points = Vec::new();
            for k in 0..20 {
                let log_rho =
                    band.0.log10() + (band.1.log10() - band.0.log10()) * (k as f64 + 0.5) / 20.0;
                for j in 0..5 {
                    if let Some(u) = image(&m, log_rho, (j as f64 + 0.5) / 5.0, dt, &observer, 0.0)
                    {
                        points.push(u);
                    }
                }
            }
            assert!(!points.is_empty());
            let grid = SkyGrid::get();
            let mut cells: Vec<(u32, u32)> = points
                .iter()
                .enumerate()
                .map(|(k, u)| (grid.cell(u), k as u32))
                .collect();
            cells.sort_unstable();
            let (kept, _) = query(&m, band, m.t0 + dt, &observer, 300.0 * ARCSEC, &cells);
            let kept = kept.expect("a tube");
            assert_eq!(kept.len(), points.len(), "delay {dt}");
        }
    }
}
