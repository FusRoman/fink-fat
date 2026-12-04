//! The JPL planetary ephemeris and the UT1 data the engine computes observer
//! positions with, and the [`KalmanContext`] built over them.
//!
//! Both are files the JPL publishes, downloaded on first use and cached:
//! the ephemeris kernels by `outfit` (under the user cache directory), the
//! UT1 data by [`crate::ut1`]. The engine only receives the loaded
//! [`EphemState`].

use fink_fat_engine::{
    engine_config::kalman_context::{KalmanContext, KalmanContextConfig},
    topocentric_kf::observer_state::EphemState,
};
use outfit::{JPLEphem, OutfitError};
use thiserror::Error;

use crate::ut1::{self, Ut1LoadError};

/// Why the ephemeris or the UT1 data could not be loaded.
#[derive(Debug, Error)]
pub enum EphemError {
    /// The planetary ephemeris, or its main-belt asteroid kernel, could not
    /// be resolved, downloaded or parsed.
    #[error("cannot load the JPL ephemeris {name}: {source}")]
    Jpl {
        /// Ephemeris identifier, e.g. `naif:DE440`.
        name: String,
        /// `outfit`'s error.
        #[source]
        source: OutfitError,
    },
    /// No UT1 data, neither downloaded nor kept on disk.
    #[error("no UT1 data, downloaded or kept on disk: {0}")]
    Ut1(#[from] Ut1LoadError),
}

/// Load the planetary ephemeris `name` with the main-belt asteroid
/// perturbers.
///
/// # Arguments
/// * `name` – Ephemeris identifier, e.g. `naif:DE440`.
///
/// # Errors
/// [`EphemError::Jpl`] when a kernel cannot be resolved, downloaded or
/// parsed.
pub fn load_jpl(name: &str) -> Result<JPLEphem, EphemError> {
    let jpl_error = |source| EphemError::Jpl {
        name: name.to_owned(),
        source,
    };
    let mut jpl = JPLEphem::try_from(name).map_err(jpl_error)?;
    jpl.with_main_belt_asteroids().map_err(jpl_error)?;
    Ok(jpl)
}

/// Load the ephemeris `ephem_name`, then the UT1 data of the EOP2 file
/// `ut1_version` (see [`ut1::load`]).
///
/// # Errors
/// See [`EphemError`].
pub fn load_state(ephem_name: &str, ut1_version: &str) -> Result<EphemState, EphemError> {
    let jpl = load_jpl(ephem_name)?;
    let ut1_provider = ut1::load(ut1_version)?;
    Ok(EphemState::new(jpl, ut1_provider))
}

/// Build the shared [`KalmanContext`] of `config`: load the ephemeris and
/// UT1 data it names, then hand them to [`KalmanContextConfig::build`].
///
/// # Errors
/// See [`EphemError`].
pub fn build_kalman_context(config: &KalmanContextConfig) -> Result<KalmanContext, EphemError> {
    let ephem_state = load_state(&config.ephem_file_name, config.ut1_version())?;
    Ok(config.build(ephem_state))
}
