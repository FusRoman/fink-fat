//! The sky path a branch is followed along by the pre-filter over a window.
//!
//! # Knots and curve
//!
//! A [`SkyKnot`] is a branch's predicted sky position and angular rates at
//! one epoch, with the radius of its search region there. The engine
//! computes knots by a full two-body prediction of the branch's filter at
//! the two ends of the pre-filter's window; between them, the position is a
//! cubic Hermite interpolation of the two knots ([`SkyCurve::Hermite`]):
//! exact at both ends, positions and rates included, and exact for any
//! motion that is a cubic in time. Over an hour the gap to the two-body
//! motion is far below an arcsecond, curvature and diurnal parallax
//! included. A straight line through one knot ([`SkyCurve::Linear`]) is the
//! fallback when a prediction fails.
//!
//! # Radius
//!
//! [`PrefilterPath::test_radius`] widens the test to the gate's search
//! region: a lineage whose region is wide (young, or long unobserved) is
//! never cut by the pre-filter before the gate had a chance to see an
//! alert.

use crate::topocentric_kf::single_kalman::update::wrap_angle;

/// A branch's predicted sky position, angular rates and search-region
/// radius at one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyKnot {
    /// Epoch (MJD TT).
    pub epoch: f64,
    /// Right ascension (rad).
    pub ra: f64,
    /// Declination (rad).
    pub dec: f64,
    /// dRA/dt (rad/day, **not** `cos(dec)`-reduced).
    pub ra_dot: f64,
    /// dDec/dt (rad/day).
    pub dec_dot: f64,
    /// Radius of the gate's search region around the position (rad); `0`
    /// when unknown.
    pub gate_radius: f64,
}

impl SkyKnot {
    /// Whether every field is finite.
    pub fn is_finite(&self) -> bool {
        [
            self.epoch,
            self.ra,
            self.dec,
            self.ra_dot,
            self.dec_dot,
            self.gate_radius,
        ]
        .iter()
        .all(|value| value.is_finite())
    }
}

/// The position of a branch on the sky as a function of time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyCurve {
    /// Straight line in `(RA, Dec)` through one knot.
    Linear(SkyKnot),
    /// Cubic Hermite interpolation between two knots, `from.epoch <
    /// to.epoch`; extrapolated as the same cubic outside them.
    Hermite {
        /// First knot.
        from: SkyKnot,
        /// Second knot.
        to: SkyKnot,
    },
}

/// Cubic polynomial in one coordinate: value and derivative of a Hermite
/// segment in the reduced time `s = (t − t0) / h`.
#[derive(Debug, Clone, Copy)]
struct HermiteSegment {
    t0: f64,
    h: f64,
    x0: f64,
    x1: f64,
    /// Rates times `h`: derivatives with respect to `s`.
    m0: f64,
    m1: f64,
}

impl HermiteSegment {
    fn new(t0: f64, h: f64, x0: f64, x1: f64, rate0: f64, rate1: f64) -> Self {
        Self {
            t0,
            h,
            x0,
            x1,
            m0: rate0 * h,
            m1: rate1 * h,
        }
    }

    fn value_at(&self, t: f64) -> f64 {
        let s = (t - self.t0) / self.h;
        let (s2, s3) = (s * s, s * s * s);
        (2.0 * s3 - 3.0 * s2 + 1.0) * self.x0
            + (s3 - 2.0 * s2 + s) * self.m0
            + (-2.0 * s3 + 3.0 * s2) * self.x1
            + (s3 - s2) * self.m1
    }

    /// Coefficients `(a, b, c)` of `dx/ds = a·s² + b·s + c`.
    fn derivative_coefficients(&self) -> (f64, f64, f64) {
        (
            6.0 * self.x0 + 3.0 * self.m0 - 6.0 * self.x1 + 3.0 * self.m1,
            -6.0 * self.x0 - 4.0 * self.m0 + 6.0 * self.x1 - 2.0 * self.m1,
            self.m0,
        )
    }

    /// Largest `|dx/dt|` for `t` in `[start, end]`.
    fn max_rate(&self, start: f64, end: f64) -> f64 {
        let (a, b, c) = self.derivative_coefficients();
        let at = |s: f64| (a * s * s + b * s + c).abs();
        let (sa, sb) = ((start - self.t0) / self.h, (end - self.t0) / self.h);
        let mut largest = at(sa).max(at(sb));
        if a != 0.0 {
            let vertex = -b / (2.0 * a);
            if (sa..=sb).contains(&vertex) {
                largest = largest.max(at(vertex));
            }
        }
        largest / self.h
    }
}

impl SkyCurve {
    /// `(RA, Dec)` segments of a Hermite curve, RA unwrapped across `±π`.
    fn hermite_segments(from: &SkyKnot, to: &SkyKnot) -> (HermiteSegment, HermiteSegment) {
        let h = to.epoch - from.epoch;
        let ra1 = from.ra + wrap_angle(to.ra - from.ra);
        (
            HermiteSegment::new(from.epoch, h, from.ra, ra1, from.ra_dot, to.ra_dot),
            HermiteSegment::new(from.epoch, h, from.dec, to.dec, from.dec_dot, to.dec_dot),
        )
    }

    /// Position at epoch `t`: `(RA, Dec)` in radians, RA wrapped by
    /// [`wrap_angle`], Dec **not** clamped (it can leave `[-π/2, π/2]` near a
    /// pole; [`SpatialBinner::key_for`](crate::sky_index::spatial_binner::SpatialBinner::key_for)
    /// clamps it).
    pub fn position_at(&self, t: f64) -> (f64, f64) {
        match self {
            Self::Linear(knot) => {
                let dt = t - knot.epoch;
                (
                    wrap_angle(knot.ra + knot.ra_dot * dt),
                    knot.dec + knot.dec_dot * dt,
                )
            }
            Self::Hermite { from, to } => {
                let (ra, dec) = Self::hermite_segments(from, to);
                (wrap_angle(ra.value_at(t)), dec.value_at(t))
            }
        }
    }

    /// Upper bound of the angular speed on the sky (rad/day) over
    /// `[start, end]`: the largest `|dRA/dt|` plus the largest `|dDec/dt|`.
    ///
    /// Two positions of the curve within the interval, `Δt` apart, are at
    /// most `rate_bound · Δt` apart on the sphere: moving along the
    /// declination, then along a parallel, covers `|ΔDec| + |ΔRA|·cos(Dec) ≤
    /// |ΔDec| + |ΔRA|`, and clamping the declination to the poles only
    /// brings points closer.
    pub fn rate_bound(&self, start: f64, end: f64) -> f64 {
        match self {
            Self::Linear(knot) => knot.ra_dot.abs() + knot.dec_dot.abs(),
            Self::Hermite { from, to } => {
                let (ra, dec) = Self::hermite_segments(from, to);
                ra.max_rate(start, end) + dec.max_rate(start, end)
            }
        }
    }

    /// Whether every knot is finite.
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Linear(knot) => knot.is_finite(),
            Self::Hermite { from, to } => from.is_finite() && to.is_finite(),
        }
    }
}

/// What the pre-filter follows a branch along over a window: its curve, and
/// the radius of its gate's search region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefilterPath {
    /// Position as a function of time.
    pub curve: SkyCurve,
    /// Largest search-region radius over the window (rad); `0` when unknown.
    pub gate_radius: f64,
}

impl PrefilterPath {
    /// A straight line through `knot`, with its search-region radius.
    pub fn linear(knot: SkyKnot) -> Self {
        Self {
            curve: SkyCurve::Linear(knot),
            gate_radius: knot.gate_radius,
        }
    }

    /// The Hermite curve between two knots, with the larger of their two
    /// search-region radii; a straight line through `from` when `to` is not
    /// strictly later.
    pub fn between(from: SkyKnot, to: SkyKnot) -> Self {
        if to.epoch <= from.epoch {
            return Self::linear(from);
        }
        Self {
            curve: SkyCurve::Hermite { from, to },
            gate_radius: from.gate_radius.max(to.gate_radius),
        }
    }

    /// The knot at the end of a Hermite curve: the start knot of the next
    /// window's path when the two windows touch. `None` for a straight line.
    pub fn end_knot(&self) -> Option<SkyKnot> {
        match self.curve {
            SkyCurve::Hermite { to, .. } => Some(to),
            SkyCurve::Linear(_) => None,
        }
    }

    /// Radius of the pre-filter test around a position in a cell of radius
    /// `cell_radius`.
    ///
    /// * Without a known search region (`gate_radius == 0`): `quick_radius`
    ///   (`quick_reject_radius_rad`), as configured.
    /// * With one: also reach every point of the search region. The test's
    ///   cone is centered on the **cell** of the position, which is up to
    ///   `cell_radius` away from the position itself, hence
    ///   `gate_radius + cell_radius`.
    pub fn test_radius(&self, quick_radius: f64, cell_radius: f64) -> f64 {
        if self.gate_radius > 0.0 {
            quick_radius.max(self.gate_radius + cell_radius)
        } else {
            quick_radius
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::f64::consts::PI;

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

    fn close(a: (f64, f64), b: (f64, f64), tolerance: f64) -> bool {
        wrap_angle(a.0 - b.0).abs() < tolerance && (a.1 - b.1).abs() < tolerance
    }

    #[test]
    fn a_straight_line_moves_linearly_and_wraps() {
        let line = SkyCurve::Linear(knot(100.0, 1.0, 0.2, 0.3, -0.1));
        assert_eq!(line.position_at(100.0), (1.0, 0.2));
        assert!(close(line.position_at(102.0), (1.6, 0.0), 1e-12));
        let (ra, _) = SkyCurve::Linear(knot(0.0, 1.0, 0.0, PI, 0.0)).position_at(1.0);
        assert!((-PI..=PI).contains(&ra));
        assert_eq!(line.rate_bound(0.0, 1.0), 0.4);
    }

    #[test]
    fn hermite_passes_through_both_knots() {
        let from = knot(10.0, 1.0, 0.2, 0.3, -0.1);
        let to = knot(10.5, 1.2, 0.1, 0.5, -0.3);
        let curve = SkyCurve::Hermite { from, to };
        assert!(close(curve.position_at(10.0), (1.0, 0.2), 1e-12));
        assert!(close(curve.position_at(10.5), (1.2, 0.1), 1e-12));
    }

    #[test]
    fn hermite_follows_the_shortest_way_across_ra_zero() {
        let from = knot(0.0, PI - 0.01, 0.0, 0.04, 0.0);
        let to = knot(0.5, -PI + 0.01, 0.0, 0.04, 0.0);
        let curve = SkyCurve::Hermite { from, to };
        let (ra, _) = curve.position_at(0.25);
        assert!(ra.abs() > PI - 0.011, "midpoint near ±π, got {ra}");
    }

    #[test]
    fn the_path_takes_the_larger_radius_and_a_degenerate_segment_is_a_line() {
        let mut from = knot(0.0, 1.0, 0.0, 0.0, 0.0);
        let mut to = knot(1.0, 1.0, 0.0, 0.0, 0.0);
        from.gate_radius = 1e-4;
        to.gate_radius = 3e-4;
        assert_eq!(PrefilterPath::between(from, to).gate_radius, 3e-4);
        assert_eq!(PrefilterPath::between(to, from), PrefilterPath::linear(to));
    }

    #[test]
    fn the_test_radius_reaches_the_search_region_from_the_cell() {
        let mut line = PrefilterPath::linear(knot(0.0, 1.0, 0.0, 0.0, 0.0));
        assert_eq!(
            line.test_radius(1e-3, 4e-3),
            1e-3,
            "unknown region: as configured"
        );
        line.gate_radius = 2e-3;
        assert_eq!(line.test_radius(1e-3, 4e-3), 6e-3);
        assert_eq!(line.test_radius(1e-2, 4e-3), 1e-2);
    }

    #[test]
    fn a_nan_knot_makes_the_curve_non_finite() {
        let good = knot(0.0, 1.0, 0.0, 0.1, 0.1);
        let bad = knot(1.0, f64::NAN, 0.0, 0.1, 0.1);
        assert!(SkyCurve::Linear(good).is_finite());
        assert!(
            !SkyCurve::Hermite {
                from: good,
                to: bad
            }
            .is_finite()
        );
    }

    /// Value and derivative of the cubic `c0 + c1·u + c2·u² + c3·u³`.
    fn cubic(c: [f64; 4], u: f64) -> (f64, f64) {
        (
            c[0] + c[1] * u + c[2] * u * u + c[3] * u * u * u,
            c[1] + 2.0 * c[2] * u + 3.0 * c[3] * u * u,
        )
    }

    proptest! {
        /// Hermite interpolation is exact on any motion cubic in time.
        #[test]
        fn hermite_is_exact_on_a_cubic_motion(
            ra_c in prop::array::uniform4(-0.5f64..0.5),
            dec_c in prop::array::uniform4(-0.5f64..0.5),
            h in 0.01f64..1.0,
            fraction in -0.5f64..1.5,
        ) {
            let at = |u: f64| {
                let (ra, ra_dot) = cubic(ra_c, u);
                let (dec, dec_dot) = cubic(dec_c, u);
                knot(u, ra, dec, ra_dot, dec_dot)
            };
            let curve = SkyCurve::Hermite { from: at(0.0), to: at(h) };
            let truth = at(fraction * h);
            prop_assert!(close(curve.position_at(truth.epoch), (truth.ra, truth.dec), 1e-9));
        }

        /// The rate bound holds at every epoch of the interval.
        #[test]
        fn the_rate_bound_holds_everywhere(
            from in (-3.0f64..3.0, -1.5f64..1.5, -1.0f64..1.0, -1.0f64..1.0),
            to in (-3.0f64..3.0, -1.5f64..1.5, -1.0f64..1.0, -1.0f64..1.0),
            h in 0.01f64..0.5,
            start in -0.2f64..0.5,
            length in 0.0f64..0.5,
            fraction in 0.0f64..=1.0,
        ) {
            let curve = SkyCurve::Hermite {
                from: knot(0.0, from.0, from.1, from.2, from.3),
                to: knot(h, to.0, to.1, to.2, to.3),
            };
            let bound = curve.rate_bound(start, start + length);
            let t = start + fraction * length;
            let dt = 1e-7;
            let (a, b) = (curve.position_at(t - dt), curve.position_at(t + dt));
            let speed = (wrap_angle(b.0 - a.0).abs() + (b.1 - a.1).abs()) / (2.0 * dt);
            prop_assert!(speed <= bound * (1.0 + 1e-6) + 1e-6, "speed {speed} > bound {bound}");
        }
    }
}
