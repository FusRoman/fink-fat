//! Why the seeding of a night fails ([`SeedingError`]).
//!
//! Every variant is a broken invariant of the caller or of the
//! configuration, never a property of the data: a night whose detections
//! give no object is a success with no orbit.

use fink_fat_orbit::OrbitError;
use photom::NightId;

use crate::{
    engine_config::error::ValidationErrors,
    seeding::{
        inter_night::InterNightError, intra_night::IntraNightError, iod::IodError,
        store::StoreError,
    },
};

/// Why the seeding cannot be set up or cannot close a night.
#[derive(Debug, thiserror::Error)]
pub enum SeedingError {
    /// The intra-night linker cannot be built.
    #[error(transparent)]
    IntraNight(#[from] IntraNightError),
    /// The inter-night search cannot be built or run.
    #[error(transparent)]
    InterNight(#[from] InterNightError),
    /// The orbit-determination configuration is invalid.
    #[error("iod {0}")]
    InvalidIodConfig(ValidationErrors),
    /// The astrometric error model's table does not load.
    #[error("astrometric error model: {0}")]
    ErrorModel(Box<OrbitError>),
    /// The night is not after the last night seeded.
    #[error("night {night} is not after the last night seeded ({last})")]
    NightNotAfterLast {
        /// The night given.
        night: NightId,
        /// The last night seeded.
        last: NightId,
    },
    /// The observer geometry of the night's tracklets cannot be computed (a
    /// detection without an MPC observatory code, an epoch outside the
    /// ephemeris).
    #[error("observer geometry: {0}")]
    Geometry(Box<OrbitError>),
    /// The store refused an operation.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The orbit determination of the chains failed.
    #[error(transparent)]
    Iod(#[from] IodError),
}
