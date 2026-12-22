//! The exact pre-filter test of one branch's path against one visit.

use std::cell::RefCell;

use photom::coordinates::equatorial::EquCoord;

use crate::sky_index::{
    healpix_binner::HealpixBinner,
    spatial_binner::{SpatialBinner, SpatialKey},
};
use crate::topocentric_kf::branching::prefilter::PrefilterPath;

thread_local! {
    /// Reused neighbor buffer: the test runs once per (branch, visit), the
    /// hottest loop of the engine, and must not allocate.
    static NEIGHBOR_CELLS: RefCell<Vec<SpatialKey>> = RefCell::new(Vec::with_capacity(9));
}

/// The cells the test of `path` consults at epoch `epoch`: the cell of the
/// path's position, then [`cell_neighborhood`] around it, written into `out`
/// (cleared first).
pub fn consulted_cells(
    path: &PrefilterPath,
    epoch: f64,
    quick_radius: f64,
    binner: &HealpixBinner,
    out: &mut Vec<SpatialKey>,
) {
    let (ra, dec) = path.curve.position_at(epoch);
    let key = binner.key_for(&EquCoord::new(ra, 0.0, dec, 0.0));
    cell_neighborhood(path, key, quick_radius, binner, out);
}

/// The cells the test of `path` consults when its position lies in cell
/// `key`: `key` and its neighbors within
/// [`PrefilterPath::test_radius`], written into `out` (cleared first).
///
/// A function of the position's **cell** only, which is what lets
/// [`cover`](super::cover) enumerate every cell the test may consult.
pub fn cell_neighborhood(
    path: &PrefilterPath,
    key: SpatialKey,
    quick_radius: f64,
    binner: &HealpixBinner,
    out: &mut Vec<SpatialKey>,
) {
    let radius = path.test_radius(quick_radius, binner.local_cell_radius(key));
    binner.neighbors_into(key, radius, out);
}

/// Does `path`, at `epoch`, land in or next to a cell holding one of the
/// visit's alerts, its search region included?
///
/// No two-body solve — the path's knots were predicted once per window —
/// just the interpolated position, plus a HEALPix neighbor lookup. `false` means "definitely nothing nearby, skip
/// the real propagation this visit"; `true` still requires the real
/// (Mahalanobis-gated) search — this is a coarse filter, not a replacement
/// for it.
///
/// # Arguments
/// * `path` – The branch's path over the current window.
/// * `epoch` – The visit's epoch (MJD TT).
/// * `quick_radius` – `quick_reject_radius_rad` (rad), the radius when the
///   path's search region is unknown (see [`PrefilterPath::test_radius`]).
/// * `binner` – HEALPix binner of the visit's alert index.
/// * `occupied` – Whether a cell holds one of the visit's alerts.
///
/// # The radius is quantized to whole cells — and must stay that way
///
/// [`HealpixBinner::neighbors_into`](crate::sky_index::spatial_binner::SpatialBinner::neighbors_into)
/// returns whole cells. Below one cell radius (at `healpix_depth: 8` that is
/// ~13.7 arcmin) it **ignores the radius entirely** and hands back a fixed
/// 3×3 block, an effective radius of ~20 arcmin, whatever
/// `quick_reject_radius_rad` says. Above, it returns the cells of a cone
/// around the cell's center.
///
/// **Do not "fix" this by measuring the real angular separation to the alerts
/// in those cells.** That was tried and reverted: it turns an `O(1)`
/// short-circuiting hash lookup into a scan of every alert in nine cells, each
/// costing a Vincenty
/// [`angular_separation`](photom::coordinates::equatorial::EquCoord::angular_separation)
/// (three `sin_cos`, a `hypot`, an `atan2`). Worse, with a radius tighter than
/// the cell block the test almost always fails, so `any` never short-circuits
/// and the full scan runs every time — in the hottest loop of the engine (once
/// per branch per visit; once per *trajectory* per night per visit in
/// `mot_analysis`). Measured: `mot_analysis` went from ~6 minutes to over 36.
///
/// If sub-cell selectivity is ever genuinely wanted, a flat-sky squared
/// distance (`dx = Δra·cos δ`, `dy = Δδ`) is ~4 flops instead of eight
/// transcendentals — but it is still `O(alerts)` where this is `O(1)`, so it
/// needs a measurement first.
pub fn might_be_in_visit(
    path: &PrefilterPath,
    epoch: f64,
    quick_radius: f64,
    binner: &HealpixBinner,
    occupied: impl Fn(SpatialKey) -> bool,
) -> bool {
    NEIGHBOR_CELLS.with(|cells| {
        let mut cells = cells.borrow_mut();
        consulted_cells(path, epoch, quick_radius, binner, &mut cells);
        cells.iter().any(|&cell| occupied(cell))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topocentric_kf::branching::prefilter::SkyKnot;

    const DEPTH: u8 = 8;

    fn path(gate_radius: f64) -> PrefilterPath {
        PrefilterPath::linear(SkyKnot {
            epoch: 0.0,
            ra: 1.0,
            dec: 0.3,
            ra_dot: 0.01,
            dec_dot: -0.005,
            gate_radius,
        })
    }

    fn cell_at(binner: &HealpixBinner, ra: f64, dec: f64) -> SpatialKey {
        binner.key_for(&EquCoord::new(ra, 0.0, dec, 0.0))
    }

    #[test]
    fn an_alert_in_the_cell_of_the_position_passes() {
        let binner = HealpixBinner::new(DEPTH);
        let (ra, dec) = path(0.0).curve.position_at(0.5);
        let alert_cell = cell_at(&binner, ra, dec);
        assert!(might_be_in_visit(
            &path(0.0),
            0.5,
            1e-3,
            &binner,
            |cell| cell == alert_cell
        ));
    }

    #[test]
    fn an_alert_far_away_fails_and_so_does_an_empty_visit() {
        let binner = HealpixBinner::new(DEPTH);
        let far = cell_at(&binner, 3.0, -0.8);
        assert!(!might_be_in_visit(
            &path(0.0),
            0.5,
            1e-3,
            &binner,
            |cell| cell == far
        ));
        assert!(!might_be_in_visit(&path(0.0), 0.5, 1e-3, &binner, |_| {
            false
        }));
    }

    #[test]
    fn without_a_search_region_the_test_is_the_three_by_three_block() {
        let binner = HealpixBinner::new(DEPTH);
        let (ra, dec) = path(0.0).curve.position_at(0.25);
        let mut cells = Vec::new();
        consulted_cells(&path(0.0), 0.25, 1e-3, &binner, &mut cells);
        assert_eq!(cells, binner.neighbors(cell_at(&binner, ra, dec), 1e-3));
        assert!(cells.len() <= 9);
    }

    #[test]
    fn a_wide_search_region_reaches_an_alert_beyond_the_block() {
        let binner = HealpixBinner::new(DEPTH);
        let (ra, dec) = path(0.0).curve.position_at(0.0);
        // An alert three cell radii north: outside the 3×3 block, inside a
        // search region of 3.3 cell radii.
        let alert_cell = cell_at(&binner, ra, dec + 3.0 * binner.cell_radius());
        let block = binner.neighbors(cell_at(&binner, ra, dec), 1e-3);
        assert!(!block.contains(&alert_cell));
        let occupied = |cell| cell == alert_cell;
        assert!(!might_be_in_visit(&path(0.0), 0.0, 1e-3, &binner, occupied));
        let region = 3.3 * binner.cell_radius();
        assert!(might_be_in_visit(
            &path(region),
            0.0,
            1e-3,
            &binner,
            occupied
        ));
    }
}
