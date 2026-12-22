//! The cells a branch's pre-filter test may consult over a time window.
//!
//! # Why a superset is guaranteed
//!
//! The test at epoch `t` ([`consulted_cells`]) reads a neighborhood of the
//! cell holding the path's position `p(t)`, a function of that cell only
//! ([`cell_neighborhood`]). [`path_coverage`] samples the window at `n + 1`
//! evenly spaced epochs, `n` chosen so that every `p(t)` of the window is
//! within [`SAMPLE_CONE_FRACTION`] of a cell radius (`ρ`) of a sample (see
//! [`SkyCurve::rate_bound`] for the distance bound). The cell holding `p(t)`
//! therefore overlaps the cone of radius `ρ` around that sample, and
//! [`HealpixBinner::cone_cells_into`] returns every cell overlapping a cone.
//! Taking the test's neighborhood around each of those cells covers every
//! cell the test can consult at any epoch of the window.
//!
//! [`consulted_cells`]: super::decision::consulted_cells
//! [`SkyCurve::rate_bound`]: super::SkyCurve::rate_bound

use crate::sky_index::{
    healpix_binner::HealpixBinner,
    spatial_binner::{SpatialBinner, SpatialKey},
};
use crate::topocentric_kf::branching::prefilter::{
    PrefilterPath, Window, decision::cell_neighborhood,
};

/// Radius of the cone around each sample, as a fraction of the binner's
/// cell radius.
///
/// Any positive value is correct; half a cell keeps a slow path (the vast
/// majority, which barely moves in an hour) to one sample and a handful of
/// cells, while a fast one is sampled more densely.
pub const SAMPLE_CONE_FRACTION: f64 = 0.5;

/// Samples are spaced so that the distance to the nearest one is at most
/// this fraction of the cone radius: the margin absorbs rounding, so a
/// position exactly on the cone's edge still counts.
const SAMPLE_SPACING_MARGIN: f64 = 0.99;

/// Most samples a path is given before it is declared [`Coverage::Wide`].
///
/// With a one-hour window and a cone of half a ~13.7′ cell, 64 samples cover
/// paths up to ~4.5°/hour — far beyond any real solar-system object; only a
/// diverged filter goes past it.
pub const MAX_SAMPLES: usize = 64;

/// What the pre-filter test of a lineage may consult over a window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Coverage {
    /// Every cell the test may consult, sorted, without duplicates.
    Cells(Vec<SpatialKey>),
    /// Too fast, too uncertain or not finite to enumerate: the lineage is a
    /// candidate at every visit.
    Wide,
}

impl Coverage {
    /// What either `self` or `other` may consult (the coverage of a
    /// lineage with several branches).
    pub fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Cells(mut a), Self::Cells(b)) => {
                a.extend(b);
                a.sort_unstable();
                a.dedup();
                Self::Cells(a)
            }
            _ => Self::Wide,
        }
    }
}

/// Number of intervals the window is cut into so that every position of
/// the path is within `cone_radius` of a sample, `None` beyond
/// [`MAX_SAMPLES`] samples or for a path that is not finite.
///
/// # Arguments
/// * `path` – The path to sample.
/// * `window` – The epochs to cover.
/// * `cone_radius` – Largest allowed distance to a sample (rad), positive.
pub fn sample_intervals(path: &PrefilterPath, window: Window, cone_radius: f64) -> Option<usize> {
    if !path.curve.is_finite() {
        return None;
    }
    // A position is at most half an interval away from a sample.
    let travel = path.curve.rate_bound(window.start, window.end) * window.duration();
    let intervals = (travel / (2.0 * cone_radius * SAMPLE_SPACING_MARGIN)).ceil();
    if !intervals.is_finite() || intervals >= MAX_SAMPLES as f64 {
        return None;
    }
    Some((intervals as usize).max(1))
}

/// Every cell the pre-filter test of `path` may consult at an epoch of
/// `window` — see the [module doc](self) for why it misses none.
///
/// # Arguments
/// * `path` – The branch's path over the window.
/// * `window` – The epochs to cover.
/// * `quick_radius` – `quick_reject_radius_rad`, as given to the test.
/// * `wide_radius` – A path whose search region is wider than this is
///   [`Coverage::Wide`] rather than registered under a large disk of cells.
/// * `binner` – The binner of the visits' alert index.
pub fn path_coverage(
    path: &PrefilterPath,
    window: Window,
    quick_radius: f64,
    wide_radius: f64,
    binner: &HealpixBinner,
) -> Coverage {
    if path.gate_radius.is_nan() || path.gate_radius > wide_radius {
        return Coverage::Wide;
    }
    let cone_radius = binner.cell_radius() * SAMPLE_CONE_FRACTION;
    let Some(intervals) = sample_intervals(path, window, cone_radius) else {
        return Coverage::Wide;
    };

    // Cells a position of the window may fall in.
    let mut position_cells = Vec::new();
    for step in 0..=intervals {
        let epoch = window.start + window.duration() * step as f64 / intervals as f64;
        let (ra, dec) = path.curve.position_at(epoch);
        binner.cone_cells_into(ra, dec, cone_radius, &mut position_cells);
    }
    position_cells.sort_unstable();
    position_cells.dedup();

    // The test's neighborhood around each of them.
    let mut cells = Vec::with_capacity(position_cells.len() * 9);
    let mut neighbors = Vec::with_capacity(9);
    for &cell in &position_cells {
        cell_neighborhood(path, cell, quick_radius, binner, &mut neighbors);
        cells.extend_from_slice(&neighbors);
    }
    cells.sort_unstable();
    cells.dedup();
    Coverage::Cells(cells)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topocentric_kf::branching::prefilter::{SkyKnot, decision::consulted_cells};
    use proptest::prelude::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    const DEPTH: u8 = 8;
    const ONE_HOUR: f64 = 1.0 / 24.0;
    const QUICK: f64 = 1e-3;
    /// Never wide by radius.
    const NO_WIDE: f64 = f64::INFINITY;

    fn knot(epoch: f64, ra: f64, dec: f64, ra_dot: f64, dec_dot: f64) -> SkyKnot {
        SkyKnot {
            epoch,
            ra,
            dec,
            ra_dot,
            dec_dot,
            gate_radius: 0.0,
        }
    }

    fn line(ra: f64, dec: f64, ra_dot: f64, dec_dot: f64) -> PrefilterPath {
        PrefilterPath::linear(knot(10.0, ra, dec, ra_dot, dec_dot))
    }

    fn cells(coverage: Coverage) -> Vec<SpatialKey> {
        match coverage {
            Coverage::Cells(cells) => cells,
            Coverage::Wide => panic!("expected cells, got a wide coverage"),
        }
    }

    #[test]
    fn a_still_path_takes_one_interval() {
        let window = Window::starting_at(10.0, ONE_HOUR);
        assert_eq!(
            sample_intervals(&line(1.0, 0.2, 0.0, 0.0), window, 1e-3),
            Some(1)
        );
    }

    #[test]
    fn a_fast_path_takes_more_intervals_and_a_runaway_one_is_wide() {
        let window = Window::starting_at(10.0, ONE_HOUR);
        // 0.24 rad/day over an hour: 0.01 rad of travel, 5 cones of 1e-3 rad.
        assert_eq!(
            sample_intervals(&line(1.0, 0.2, 0.24, 0.0), window, 1e-3),
            Some(6)
        );
        assert_eq!(
            sample_intervals(&line(1.0, 0.2, 100.0, 0.0), window, 1e-3),
            None
        );
        let binner = HealpixBinner::new(DEPTH);
        let runaway = line(1.0, 0.2, 100.0, 0.0);
        assert_eq!(
            path_coverage(&runaway, window, QUICK, NO_WIDE, &binner),
            Coverage::Wide
        );
    }

    #[test]
    fn a_non_finite_or_too_uncertain_path_is_wide() {
        let binner = HealpixBinner::new(DEPTH);
        let window = Window::starting_at(10.0, ONE_HOUR);
        let nan = line(1.0, 0.2, f64::NAN, 0.0);
        assert_eq!(
            path_coverage(&nan, window, QUICK, NO_WIDE, &binner),
            Coverage::Wide
        );
        let mut uncertain = line(1.0, 0.2, 0.0, 0.0);
        uncertain.gate_radius = 0.1;
        assert_eq!(
            path_coverage(&uncertain, window, QUICK, 0.05, &binner),
            Coverage::Wide
        );
        assert_ne!(
            path_coverage(&uncertain, window, QUICK, 0.2, &binner),
            Coverage::Wide
        );
    }

    #[test]
    fn a_still_path_covers_a_small_block_holding_its_own_neighborhood() {
        let binner = HealpixBinner::new(DEPTH);
        let still = line(1.0, 0.2, 0.0, 0.0);
        let window = Window::starting_at(10.0, ONE_HOUR);
        let covered = cells(path_coverage(&still, window, QUICK, NO_WIDE, &binner));
        let mut consulted = Vec::new();
        consulted_cells(&still, 10.0, QUICK, &binner, &mut consulted);
        assert!(
            consulted
                .iter()
                .all(|cell| covered.binary_search(cell).is_ok())
        );
        assert!(covered.len() <= 36, "{} cells", covered.len());
    }

    #[test]
    fn the_union_merges_cells_and_wide_wins() {
        let a = Coverage::Cells(vec![SpatialKey(1), SpatialKey(3)]);
        let b = Coverage::Cells(vec![SpatialKey(3), SpatialKey(2)]);
        assert_eq!(
            a.clone().union(b),
            Coverage::Cells(vec![SpatialKey(1), SpatialKey(2), SpatialKey(3)])
        );
        assert_eq!(a.union(Coverage::Wide), Coverage::Wide);
    }

    /// A path: a line, or a Hermite curve between two knots half a day
    /// apart, with a search region from none to ~30′.
    fn any_path() -> impl Strategy<Value = PrefilterPath> {
        let knot_at = |epoch: f64| {
            (-PI..PI, -FRAC_PI_2..FRAC_PI_2, -0.5f64..0.5, -0.5f64..0.5)
                .prop_map(move |(ra, dec, ra_dot, dec_dot)| knot(epoch, ra, dec, ra_dot, dec_dot))
        };
        let curve = prop_oneof![
            knot_at(9.8).prop_map(PrefilterPath::linear),
            (
                knot_at(9.9),
                (-0.02f64..0.02, -0.02f64..0.02, -0.5f64..0.5, -0.5f64..0.5)
            )
                .prop_map(|(from, (dra, ddec, ra_dot, dec_dot))| {
                    let to = knot(10.4, from.ra + dra, from.dec + ddec, ra_dot, dec_dot);
                    PrefilterPath::between(from, to)
                }),
        ];
        (curve, prop_oneof![Just(0.0), 0.0f64..0.009]).prop_map(|(mut path, gate_radius)| {
            path.gate_radius = gate_radius;
            path
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// The property the index rests on: whatever the path and the epoch
        /// of the window, every cell the exact test consults is covered.
        #[test]
        fn every_consulted_cell_is_covered(
            path in any_path(),
            duration in 0.0f64..0.1,
            fraction in 0.0f64..=1.0,
            quick in prop_oneof![Just(QUICK), 1e-4f64..0.02],
        ) {
            let binner = HealpixBinner::new(DEPTH);
            let window = Window::starting_at(10.0, duration);
            let Coverage::Cells(covered) = path_coverage(&path, window, quick, NO_WIDE, &binner) else {
                return Ok(());
            };
            let mut consulted = Vec::new();
            for epoch in [window.start, window.end, window.start + fraction * duration] {
                consulted_cells(&path, epoch, quick, &binner, &mut consulted);
                for cell in &consulted {
                    prop_assert!(covered.binary_search(cell).is_ok(), "cell {cell:?} at {epoch}");
                }
            }
        }

        /// Near the poles, where the declination leaves `[-π/2, π/2]` and is
        /// clamped.
        #[test]
        fn every_consulted_cell_is_covered_across_a_pole(
            ra in -PI..PI,
            distance in 0.0f64..0.01,
            dec_dot in -0.5f64..0.5,
            ra_dot in -2.0f64..2.0,
            fraction in 0.0f64..=1.0,
            north in any::<bool>(),
        ) {
            let binner = HealpixBinner::new(DEPTH);
            let dec = if north { FRAC_PI_2 - distance } else { -FRAC_PI_2 + distance };
            let path = line(ra, dec, ra_dot, dec_dot);
            let window = Window::starting_at(10.0, ONE_HOUR);
            let Coverage::Cells(covered) = path_coverage(&path, window, QUICK, NO_WIDE, &binner) else {
                return Ok(());
            };
            let mut consulted = Vec::new();
            consulted_cells(&path, window.start + fraction * ONE_HOUR, QUICK, &binner, &mut consulted);
            for cell in &consulted {
                prop_assert!(covered.binary_search(cell).is_ok());
            }
        }
    }
}
