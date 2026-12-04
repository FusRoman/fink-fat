//! # Shared Kalman runtime context configuration (`KalmanContextConfig`)
//!
//! This module bundles the ephemeris/UT1 state shared by every Kalman
//! hypothesis in the engine (loaded once and reference-counted) together
//! with the per-hypothesis tuning knobs from
//! [`crate::engine_config::single_kalman_config::KalmanConfig`], producing a
//! ready-to-use [`KalmanContext`] via [`KalmanContextConfig::build`].
//!
//! The engine does not load the ephemeris itself: the JPL kernels and the
//! UT1 data are downloaded and cached by `fink_fat_io::ephem`, whose
//! `build_kalman_context` reads [`KalmanContextConfig::ephem_file_name`] and
//! [`KalmanContextConfig::ut1_file_version`], loads the
//! [`EphemState`] and hands it to [`KalmanContextConfig::build`]. Loading is
//! comparatively expensive, so the context is built once at startup and
//! shared (via `Arc`) across all banks/hypotheses rather than
//! per-hypothesis.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    engine_config::{
        Validate,
        error::{FieldError, prefix_errors},
        single_kalman_config::KalmanConfig,
        validate_helpers::check_non_empty,
    },
    topocentric_kf::observer_state::EphemState,
};

/// Configuration used to build the shared [`KalmanContext`] at engine startup.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KalmanContextConfig {
    /// Ephemeris source identifier, loaded by `fink_fat_io::ephem`.
    ///
    /// Format
    /// ------
    /// A backend-specific string, e.g. `"naif:DE440"` selects the DE440
    /// planetary ephemeris via the ANISE-backed NAIF SPK reader. No
    /// `units.rs` parser applies —
    /// this is an opaque identifier, not a physical quantity.
    pub ephem_file_name: String,

    /// Optional UT1 (Earth-orientation) file version to load alongside the
    /// ephemeris.
    ///
    /// `None` selects
    /// [`ut1::DEFAULT_VERSION`](crate::topocentric_kf::ut1::DEFAULT_VERSION);
    /// `Some(version)` pins a specific EOP2 file of the JPL.
    pub ut1_file_version: Option<String>,

    /// Per-hypothesis Kalman filter tuning shared by every hypothesis built
    /// from this context. See [`KalmanConfig`].
    pub config: KalmanConfig,
}

impl KalmanContextConfig {
    /// Build the shared [`KalmanContext`] from the loaded ephemeris.
    ///
    /// # Arguments
    /// * `ephem_state` – Ephemeris and UT1 data loaded from
    ///   [`Self::ephem_file_name`] and [`Self::ut1_version`].
    pub fn build(&self, ephem_state: EphemState) -> KalmanContext {
        KalmanContext::new(self.config.clone(), ephem_state)
    }

    /// EOP2 file of the JPL the UT1 data comes from:
    /// [`Self::ut1_file_version`], or
    /// [`ut1::DEFAULT_VERSION`](crate::topocentric_kf::ut1::DEFAULT_VERSION).
    pub fn ut1_version(&self) -> &str {
        self.ut1_file_version
            .as_deref()
            .unwrap_or(crate::topocentric_kf::ut1::DEFAULT_VERSION)
    }
}

impl Default for KalmanContextConfig {
    fn default() -> Self {
        Self {
            ephem_file_name: "naif:DE440".to_string(),
            ut1_file_version: None,
            config: Default::default(),
        }
    }
}

impl Validate for KalmanContextConfig {
    /// Validate internal consistency, accumulating every failure found
    /// instead of stopping at the first one.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();

        if let Some(e) = check_non_empty(
            "ephem_file_name",
            &self.ephem_file_name,
            "set ephem_file_name to a valid ephemeris source identifier, e.g. \"naif:DE440\"",
        ) {
            errors.push(e);
        }

        if let Err(e) = self.config.validate() {
            errors.extend(prefix_errors(e, "config"));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// Runtime context shared by every Kalman hypothesis: the ephemeris and UT1
/// data (behind an `Arc`, cheap to clone) and the filter tuning.
#[derive(Debug, Clone)]
pub struct KalmanContext {
    /// Planetary ephemeris and UT1 data, loaded once.
    pub ephem_state: Arc<EphemState>,
    /// Per-hypothesis Kalman filter tuning.
    pub config: KalmanConfig,
}

impl KalmanContext {
    /// Context of `config` over an already loaded ephemeris.
    pub fn new(config: KalmanConfig, ephem_state: EphemState) -> Self {
        Self {
            ephem_state: Arc::new(ephem_state),
            config,
        }
    }

    pub fn get_ephem(&self) -> &EphemState {
        &self.ephem_state
    }

    pub fn get_q0(&self) -> f64 {
        self.config.q0
    }

    pub fn get_dt_ref(&self) -> f64 {
        self.config.dt_ref
    }

    pub fn get_inflation_chi2_threshold(&self) -> f64 {
        self.config.inflation_chi2_threshold
    }

    pub fn get_max_inflation(&self) -> f64 {
        self.config.max_inflation
    }
}
