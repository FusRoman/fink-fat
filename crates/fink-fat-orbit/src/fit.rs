//! Fitting an orbit: Gauss IOD, then the differential correction.
//!
//! Three entry points, from the cheapest to the most complete:
//!
//! - [`fit_gauss`]: Gauss initial orbit determination alone, the orbit and
//!   its RMS of normalized residuals (the seeding's verdict on a chain);
//! - [`fit_from_elements`]: differential correction from an orbit the caller
//!   already has (a previous fit, a Kalman state);
//! - [`fit_seedless`]: Gauss, then the correction from its orbit, falling
//!   back to the Gauss orbit when the correction fails ([`OrbitFit`]).
//!
//! All of them take the observations as a slice of references, from any
//! datasets, with their uncertainties already prepared
//! ([`crate::prepare::ErrorModel::prepare`]) and their observer states in
//! the geometry ([`crate::geometry::ObserverGeometry::insert`]).
//!
//! # Reproducibility
//!
//! Gauss draws Monte-Carlo noise realizations of its triplets. The generator
//! is a `SmallRng` seeded by the caller's `seed` and nothing else: the same
//! observations with the same seed give the same orbit, whatever the thread
//! or the order the fits run in. [`seed_from_ids`] derives a seed from the
//! observations themselves.

use outfit::{
    DifferentialCorrectionConfig, DifferentialCorrectionOutput, EquinoctialElements, Gauss,
    IODMethod, JPLEphem, OrbitalElements, OutfitError, differential_correction_from_elements,
    initial_orbit_determination::IODContext,
};
use photom::observation_dataset::{ObsId, observation::Observation};
use rand::{SeedableRng, rngs::SmallRng};

use crate::{error::OrbitError, geometry::ObserverGeometry};

/// A Gauss orbit and its quality.
#[derive(Debug, Clone)]
pub struct GaussFit {
    /// The best orbit over the triplets tried.
    pub orbit: OrbitalElements,
    /// RMS of the normalized residuals of all the observations against
    /// `orbit` (residual / σ): about 1 for an orbit that explains the
    /// observations within their uncertainties.
    pub normalized_rms: f64,
}

/// The outcome of [`fit_seedless`].
#[derive(Debug)]
pub enum OrbitFit {
    /// The correction converged from the Gauss orbit.
    Corrected {
        /// The Gauss orbit the correction started from.
        gauss: GaussFit,
        /// The correction's full output: elements, covariance, residuals and
        /// selection of every observation, status. Boxed: it is far larger
        /// than the failure variant.
        correction: Box<DifferentialCorrectionOutput>,
    },
    /// The correction failed; the Gauss orbit is the best orbit available.
    GaussOnly {
        /// The Gauss orbit.
        gauss: GaussFit,
        /// Why the correction failed.
        correction_error: OutfitError,
    },
}

impl OrbitFit {
    /// The Gauss orbit, whichever way the fit ended.
    pub fn gauss(&self) -> &GaussFit {
        match self {
            OrbitFit::Corrected { gauss, .. } | OrbitFit::GaussOnly { gauss, .. } => gauss,
        }
    }
}

/// A seed for the Gauss generator, derived from observation ids.
///
/// FNV-1a over the ids, in the given order: give them in a canonical order
/// (e.g. by epoch, then id) for the seed to depend on the set of
/// observations only.
pub fn seed_from_ids(ids: impl IntoIterator<Item = ObsId>) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    ids.into_iter().fold(OFFSET, |hash, id| {
        id.to_le_bytes()
            .iter()
            .fold(hash, |h, &byte| (h ^ u64::from(byte)).wrapping_mul(PRIME))
    })
}

/// Gauss initial orbit determination of one object.
///
/// # Arguments
///
/// - `observations` — the object's observations, sorted by epoch, with
///   prepared uncertainties and their observer states in `geometry`.
/// - `gauss` — the configured method.
/// - `geometry`, `jpl` — observer states and planetary ephemeris.
/// - `seed` — seed of the Monte-Carlo generator (see the
///   [module documentation](self#reproducibility)).
///
/// # Errors
///
/// [`OrbitError::Outfit`]: no feasible triplet, no viable orbit, an
/// observation missing from `geometry`, …
pub fn fit_gauss(
    observations: &[&Observation],
    gauss: &Gauss,
    geometry: &ObserverGeometry,
    jpl: &JPLEphem,
    seed: u64,
) -> Result<GaussFit, OrbitError> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let result = gauss.fit_observations(
        observations,
        &IODContext::new(geometry.cache(), jpl),
        &mut rng,
    )?;
    Ok(GaussFit {
        orbit: result.orbital_elements().clone(),
        normalized_rms: result.orbit_quality(),
    })
}

/// Differential correction of one object from a given orbit.
///
/// # Arguments
///
/// - `observations` — as for [`fit_gauss`].
/// - `start` — the starting orbit.
/// - `config` — tuning of the correction (propagator, outlier rejection, …).
/// - `geometry`, `jpl` — observer states and planetary ephemeris.
///
/// # Returns
///
/// The correction's full output; check its `status` before treating the
/// orbit as converged.
///
/// # Errors
///
/// [`OrbitError::Outfit`]: divergence, singular normal matrix, …
pub fn fit_from_elements(
    observations: &[&Observation],
    start: &EquinoctialElements,
    config: &DifferentialCorrectionConfig,
    geometry: &ObserverGeometry,
    jpl: &JPLEphem,
) -> Result<DifferentialCorrectionOutput, OrbitError> {
    Ok(differential_correction_from_elements(
        observations,
        start,
        geometry.cache(),
        jpl,
        config,
    )?)
}

/// Gauss, then the differential correction from the Gauss orbit.
///
/// # Arguments
///
/// As [`fit_gauss`], plus the correction's `config`.
///
/// # Returns
///
/// [`OrbitFit::Corrected`], or [`OrbitFit::GaussOnly`] when the correction
/// fails (or the Gauss orbit does not convert to equinoctial elements): the
/// Gauss orbit is then still a usable, if coarser, result.
///
/// # Errors
///
/// Only the Gauss step's: without a Gauss orbit there is nothing to return.
pub fn fit_seedless(
    observations: &[&Observation],
    gauss: &Gauss,
    config: &DifferentialCorrectionConfig,
    geometry: &ObserverGeometry,
    jpl: &JPLEphem,
    seed: u64,
) -> Result<OrbitFit, OrbitError> {
    let gauss_fit = fit_gauss(observations, gauss, geometry, jpl, seed)?;
    let corrected = gauss_fit
        .orbit
        .to_equinoctial()
        .and_then(|orbit| {
            orbit.as_equinoctial().ok_or_else(|| {
                OutfitError::InvalidConversion("Gauss orbit to equinoctial elements".into())
            })
        })
        .and_then(|start| {
            differential_correction_from_elements(
                observations,
                &start,
                geometry.cache(),
                jpl,
                config,
            )
        });
    Ok(match corrected {
        Ok(correction) => OrbitFit::Corrected {
            gauss: gauss_fit,
            correction: Box::new(correction),
        },
        Err(correction_error) => OrbitFit::GaussOnly {
            gauss: gauss_fit,
            correction_error,
        },
    })
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn the_seed_depends_on_the_ids_and_their_order() {
        assert_eq!(seed_from_ids([1, 2, 3]), seed_from_ids([1, 2, 3]));
        assert_ne!(seed_from_ids([1, 2, 3]), seed_from_ids([1, 2, 4]));
        assert_ne!(seed_from_ids([1, 2, 3]), seed_from_ids([3, 2, 1]));
    }

    proptest! {
        /// Distinct id lists of the same length almost never share a seed.
        #[test]
        fn prop_distinct_ids_give_distinct_seeds(
            a in prop::collection::vec(any::<u64>(), 1..10),
            b in prop::collection::vec(any::<u64>(), 1..10),
        ) {
            prop_assume!(a != b);
            prop_assert_ne!(seed_from_ids(a), seed_from_ids(b));
        }
    }
}
