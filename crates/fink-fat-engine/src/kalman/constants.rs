//! Physical constants and numerical bounds of the filter.

/// Speed of light in astronomical units per day.
///
/// Consistent with the IAU 2009 / DE440 value (`c = 299_792.458 km/s`,
/// `1 AU = 149_597_870.7 km`, `1 day = 86_400 s`). Used to convert the
/// topocentric range `ρ` into a light-time delay `τ = ρ / c`.
pub const C_AU_PER_DAY: f64 = 173.144_632_674_240_57;

/// Sane lower bound on a filter's topocentric range estimate ρ (AU),
/// used to reject covariance propagation before `jacobian_attr_to_cart`
/// becomes numerically ill-conditioned.
///
/// Four of that Jacobian's six columns scale linearly with ρ, so as ρ
/// drifts toward 0 the matrix approaches rank-2 without ever being
/// *exactly* singular — `try_inverse()` still succeeds but returns hugely
/// amplified entries, silently inflating the propagated covariance by many
/// orders of magnitude. Wide guard-rail, not a tight physical bound: SSOs
/// in a typical survey's tracked population range roughly 0.5-10 AU, so
/// `1e-4` AU is already many orders of magnitude below any real target and
/// only ever triggers on numerically drifted states.
pub const MIN_RHO_AU: f64 = 1e-4;

/// Sane upper bound on ρ (AU) — same rationale as [`MIN_RHO_AU`], the other
/// side of the same ill-conditioning mechanism.
pub const MAX_RHO_AU: f64 = 1e6;
