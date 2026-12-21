//! Conversions between orbital element representations.

use outfit::{EquinoctialElements, KeplerianElements, OrbitalElements};

use crate::error::OrbitError;

/// The equinoctial form of `orbit`, the representation the differential
/// correction starts from.
///
/// # Errors
///
/// [`OrbitError::Conversion`] for an orbit Outfit cannot convert (degenerate).
pub fn to_equinoctial(orbit: &OrbitalElements) -> Result<EquinoctialElements, OrbitError> {
    orbit
        .to_equinoctial()
        .map_err(|e| OrbitError::Conversion(e.to_string()))?
        .as_equinoctial()
        .ok_or_else(|| OrbitError::Conversion("not equinoctial after conversion".into()))
}

/// The Keplerian form of `orbit`.
///
/// # Errors
///
/// [`OrbitError::Conversion`] for an orbit Outfit cannot convert (degenerate,
/// or parabolic).
pub fn to_keplerian(orbit: &OrbitalElements) -> Result<KeplerianElements, OrbitError> {
    orbit
        .to_keplerian()
        .map_err(|e| OrbitError::Conversion(e.to_string()))?
        .as_keplerian()
        .ok_or_else(|| OrbitError::Conversion("not Keplerian after conversion".into()))
}
