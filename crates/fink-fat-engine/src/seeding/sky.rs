//! Sky geometry on unit vectors, equatorial mean J2000 axes.
//!
//! Angles are in radians unless a name says otherwise. Offsets in a tangent
//! plane are gnomonic: for a direction `l` and a tangent point `u₀` with
//! local east `e` and north `n`,
//!
//! $$\xi = \frac{l \cdot e}{l \cdot u_0}, \qquad \eta = \frac{l \cdot n}{l \cdot u_0}.$$

use nalgebra::Vector3;

/// One arcsecond, in radians.
pub const ARCSEC: f64 = std::f64::consts::PI / 180.0 / 3600.0;
/// One arcminute, in radians.
pub const ARCMIN: f64 = 60.0 * ARCSEC;

/// Unit vector of the direction `(ra, dec)`.
#[inline]
pub fn unit(ra: f64, dec: f64) -> Vector3<f64> {
    let (sd, cd) = dec.sin_cos();
    let (sr, cr) = ra.sin_cos();
    Vector3::new(cd * cr, cd * sr, sd)
}

/// `(ra, dec)` of a non-zero vector, `ra` in `[0, 2π)`.
#[inline]
pub fn radec(v: &Vector3<f64>) -> (f64, f64) {
    let ra = v.y.atan2(v.x).rem_euclid(std::f64::consts::TAU);
    let dec = (v.z / v.norm()).clamp(-1.0, 1.0).asin();
    (ra, dec)
}

/// Local east and north unit vectors at `(ra, dec)`.
#[inline]
pub fn east_north(ra: f64, dec: f64) -> (Vector3<f64>, Vector3<f64>) {
    let (sd, cd) = dec.sin_cos();
    let (sr, cr) = ra.sin_cos();
    (
        Vector3::new(-sr, cr, 0.0),
        Vector3::new(-sd * cr, -sd * sr, cd),
    )
}

/// A tangent plane: gnomonic offsets around a reference direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tangent {
    /// The tangent point.
    pub u0: Vector3<f64>,
    /// Local east at the tangent point.
    pub east: Vector3<f64>,
    /// Local north at the tangent point.
    pub north: Vector3<f64>,
}

impl Tangent {
    /// The tangent plane at `(ra, dec)`.
    pub fn new(ra: f64, dec: f64) -> Self {
        let (east, north) = east_north(ra, dec);
        Self {
            u0: unit(ra, dec),
            east,
            north,
        }
    }

    /// Gnomonic offsets `(ξ, η)`, in radians, of the direction `l` (any norm).
    #[inline]
    pub fn offsets(&self, l: &Vector3<f64>) -> (f64, f64) {
        let w = l.dot(&self.u0);
        (l.dot(&self.east) / w, l.dot(&self.north) / w)
    }

    /// Direction of the offsets `(ξ, η)` (the inverse projection).
    #[inline]
    pub fn direction(&self, xi: f64, eta: f64) -> Vector3<f64> {
        (self.u0 + self.east * xi + self.north * eta).normalize()
    }
}

/// Median of the finite values of `values`; `NaN` when there is none.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn east_offsets_are_positive_and_north_ones_negative_below() {
        let t = Tangent::new(1.0, 0.3);
        let (xi, eta) = t.offsets(&unit(1.001, 0.299));
        assert!(xi > 0.0 && eta < 0.0);
    }

    #[test]
    fn median_of_even_and_odd_lengths() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert!(median(&[f64::NAN]).is_nan());
    }

    proptest! {
        /// Projecting then unprojecting gives the direction back.
        #[test]
        fn prop_tangent_round_trip(
            ra in 0.0..std::f64::consts::TAU,
            dec in -1.5..1.5f64,
            d_ra in -0.05..0.05f64,
            d_dec in -0.05..0.05f64,
        ) {
            let t = Tangent::new(ra, dec);
            let l = unit(ra + d_ra, (dec + d_dec).clamp(-1.55, 1.55));
            let (xi, eta) = t.offsets(&l);
            prop_assert!((t.direction(xi, eta) - l).norm() < 1e-12);
        }

        /// `radec` inverts `unit`.
        #[test]
        fn prop_radec_inverts_unit(ra in 0.0..std::f64::consts::TAU, dec in -1.5..1.5f64) {
            let (r, d) = radec(&unit(ra, dec));
            prop_assert!((r - ra).abs() < 1e-12 || (r - ra).abs() > std::f64::consts::TAU - 1e-12);
            prop_assert!((d - dec).abs() < 1e-12);
        }
    }
}
