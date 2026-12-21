//! Orbit fitting for fink-fat, on observations from any number of datasets.
//!
//! The engine's seeding fits orbits to detections kept over up to 15 nights,
//! whose nightly datasets are long gone; the explorer fits whole lineages read
//! back from the database. Both go through this crate, so a given set of
//! observations gets the same orbit either way.
//!
//! A fit takes three steps, each in its own module:
//!
//! 1. [`prepare`] — the astrometric uncertainties: error-model floor, then
//!    batch correction ([`ErrorModel::prepare`]);
//! 2. [`geometry`] — the observer's heliocentric state at every epoch,
//!    computed once per observatory and epoch and kept over a window of
//!    nights ([`ObserverGeometry`]);
//! 3. [`fit`] — Gauss initial orbit determination ([`fit_gauss`]), the
//!    differential correction ([`fit_from_elements`]), or both
//!    ([`fit_seedless`]).
//!
//! ```rust,ignore
//! use fink_fat_orbit::{ErrorModel, ObserverGeometry, fit_gauss, seed_from_ids};
//!
//! let errors = ErrorModel::new(ObsErrorModel::LSST, DEFAULT_GAP_MAX_DAYS)?; // once
//! let mut geometry = ObserverGeometry::new();                               // once
//! geometry.insert(&night_observations, &jpl, &ut1)?;                        // each night
//!
//! let prepared = errors.prepare(&object_observations);                      // each fit
//! let prepared: Vec<&Observation> = prepared.iter().collect();
//! let seed = seed_from_ids(prepared.iter().map(|o| *o.id()));
//! let fit = fit_gauss(&prepared, &gauss, &geometry, &jpl, seed)?;
//! ```
//!
//! [`elements`] converts the resulting orbits; every failure is an
//! [`OrbitError`].

pub mod elements;
pub mod error;
pub mod fit;
pub mod geometry;
pub mod prepare;

pub use elements::{to_equinoctial, to_keplerian};
pub use error::OrbitError;
pub use fit::{GaussFit, OrbitFit, fit_from_elements, fit_gauss, fit_seedless, seed_from_ids};
pub use geometry::{ObserverGeometry, ObserverState};
pub use prepare::{DEFAULT_GAP_MAX_DAYS, ErrorModel};
