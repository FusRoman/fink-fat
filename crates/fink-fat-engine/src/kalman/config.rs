//! The tuning of the filter (`KalmanConfig`).
//!
//! This module defines [`KalmanConfig`], the small set of parameters that
//! tune the process-noise model and two-body-propagation solver shared by
//! every lineage filter. It is distinct from
//! [`crate::engine_config::kalman_context::KalmanContextConfig`], which
//! bundles this configuration together with the shared ephemeris/UT1 state
//! needed to actually run the filter.

use outfit::kepler::SolverType;
use serde::{Deserialize, Serialize};

use crate::seeding::sky::ARCSEC;

use crate::engine_config::{
    Validate,
    error::FieldError,
    units::{de_angle_rad, de_time_days},
    validate_helpers::{check_finite_in_range, check_finite_nonneg, check_finite_positive},
};

/// Default [`KalmanConfig::model_noise`], arcsec: none (see its doc).
pub const DEFAULT_MODEL_NOISE_ARCSEC: f64 = 0.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KalmanConfig {
    /// Baseline acceleration process-noise power spectral density.
    ///
    /// Units
    /// -----
    /// - Canonical: **AU² day⁻³**.
    ///
    /// Context
    /// -------
    /// Controls how quickly the filter's positional uncertainty grows
    /// between updates absent any perturbation-scaling correction (see
    /// `dt_ref`). Larger values make the filter more tolerant of unmodeled
    /// dynamics at the cost of wider (less informative) predicted search
    /// regions; smaller values assume the two-body/Kepler model is nearly
    /// exact.
    ///
    /// Serialization
    /// -------------
    /// No `units.rs` parser is applied: AU²·day⁻³ is a compound unit outside
    /// the `<value> <unit>` grammar this crate's unit parser supports, so
    /// the value must be supplied directly in canonical units.
    pub q0: f64,

    /// Reference interval beyond which perturbation scaling activates.
    ///
    /// Units
    /// -----
    /// - Canonical: **days**.
    ///
    /// YAML forms
    /// ---------
    /// - numeric (already in days): `1.0`
    /// - string with units: `"24 hour"`, `"1 day"`
    ///
    /// Serialization
    /// -------------
    /// Parsed with [`de_time_days`].
    #[serde(deserialize_with = "de_time_days")]
    pub dt_ref: f64,

    /// Solver used for the Kepler-equation fit during two-body propagation.
    ///
    /// See [`outfit::kepler::SolverType`] for the accepted YAML variants.
    pub solver_type: SolverType,

    /// χ²(2) dead-zone threshold for the fading-memory covariance inflation.
    ///
    /// Units
    /// -----
    /// Dimensionless (chi-square statistic).
    ///
    /// Context
    /// -------
    /// As long as the smoothed NIS (`nis_ema`) stays below this value the
    /// filter is deemed statistically consistent and its covariance is
    /// transported unchanged (inflation factor `λ = 1`). Inflation only
    /// engages once `nis_ema` exceeds this threshold, so a well-behaved
    /// filter is never perturbed. `5.991` is the χ²(2) upper 95% quantile.
    ///
    /// Serialization
    /// -------------
    /// No `units.rs` parser is applied: a bare dimensionless statistic.
    pub inflation_chi2_threshold: f64,

    /// Maximum per-step covariance inflation factor `λ`.
    ///
    /// Units
    /// -----
    /// Dimensionless multiplier, must be `>= 1.0`.
    ///
    /// Context
    /// -------
    /// Caps how aggressively a single propagation may re-open the
    /// covariance. A catastrophic NIS would otherwise inflate `P` by a huge
    /// factor in one step (an outlier over-reaction); clamping spreads the
    /// recovery over a few predictions, keeping the transport smooth while
    /// still converging quickly back into the consistency dead-zone.
    ///
    /// Serialization
    /// -------------
    /// No `units.rs` parser is applied: a bare dimensionless multiplier.
    pub max_inflation: f64,

    /// Floor on the angular-position variance `P[0,0]`/`P[1,1]` after a
    /// measurement update, expressed as a fraction of that observation's
    /// own measurement-noise variance `R[0,0]`/`R[1,1]`.
    ///
    /// Units
    /// -----
    /// Dimensionless ratio, `[0, 1]` (bounds inclusive).
    ///
    /// Context
    /// -------
    /// Nothing else in the update pipeline stops `Var(α)`/`Var(δ)` from
    /// shrinking arbitrarily far below the real astrometric precision of
    /// the data (a run of closely-spaced real updates, e.g. several
    /// exposures in the same visit, can do this in a handful of steps).
    /// Once that happens, the innovation covariance `S = P[0:2,0:2] + R`
    /// approaches its floor `R`, `S⁻¹` grows very large, and even a modest
    /// ρ↔angle covariance in `P` gets amplified into a destabilizing
    /// correction on ρ — this floor keeps the filter from ever becoming
    /// more confident about the angles than the astrometry itself
    /// justifies. `0.0` disables the floor.
    ///
    /// Serialization
    /// -------------
    /// No `units.rs` parser is applied: a bare dimensionless ratio.
    pub min_angular_variance_ratio: f64,

    /// Model noise `σ_model`: the angular error of a prediction that the
    /// two-body model does not represent (annual aberration, planetary
    /// perturbations, catalogue systematics), added in quadrature to each
    /// detection's astrometric error: `R_eff = R + σ_model²·I`.
    ///
    /// Units
    /// -----
    /// Radians (rad), `>= 0`.
    ///
    /// Context
    /// -------
    /// `0` trusts the two-body model and the alert errors exactly. Set it
    /// when the predictions of true detections are systematically worse than
    /// those errors: the normalized innovation squared (NIS) of the true
    /// associations, measured with `mot_analysis` (fink-fat-eval), should
    /// follow χ²(2). On the simulated LSST alerts it does with
    /// `model_noise = 0` (and `q0 = 1e-13`); 0.5″ already made `S` 100 to
    /// 700 times too large (median NIS 0.002 instead of 1.39).
    ///
    /// `R_eff` is used in the innovation covariance `S` and the Joseph
    /// update. The angular variance floor (`min_angular_variance_ratio`)
    /// keeps following the detection's own `R`: based on `R_eff`, it would
    /// keep `P` from tightening below `σ_model` and widen every search
    /// region (measured on the smoke bench: 2.4× to 4× more foreign
    /// detections).
    ///
    /// Serialization
    /// -------------
    /// Parsed by [`de_angle_rad`]: a bare number is radians; a string
    /// carries its unit (`"2 arcsec"`, `"0.5 arcmin"`).
    #[serde(deserialize_with = "de_angle_rad")]
    pub model_noise: f64,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            q0: 1e-16,
            dt_ref: 1.,
            solver_type: SolverType::default(),
            inflation_chi2_threshold: 5.991,
            max_inflation: 5.0,
            min_angular_variance_ratio: 1e-4,
            model_noise: DEFAULT_MODEL_NOISE_ARCSEC * ARCSEC,
        }
    }
}

impl Validate for KalmanConfig {
    /// Validate internal consistency and numeric ranges, accumulating every
    /// failure found instead of stopping at the first one.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let mut errors = Vec::new();

        if let Some(e) = check_finite_nonneg(
            "q0",
            self.q0,
            "set q0 to a non-negative acceleration process-noise PSD, e.g. 1e-16 (AU^2/day^3)",
        ) {
            errors.push(e);
        }
        if let Some(e) = check_finite_positive(
            "dt_ref",
            self.dt_ref,
            "set dt_ref to a strictly positive duration, e.g. 1.0 or \"24 hour\" (days)",
        ) {
            errors.push(e);
        }
        if let Some(e) = check_finite_positive(
            "inflation_chi2_threshold",
            self.inflation_chi2_threshold,
            "set inflation_chi2_threshold to a strictly positive chi-square statistic, e.g. 5.991 (chi2(2) 95%)",
        ) {
            errors.push(e);
        }
        if let Some(e) = check_finite_in_range(
            "max_inflation",
            self.max_inflation,
            1.0,
            f64::INFINITY,
            "set max_inflation to a value >= 1.0, e.g. 5.0",
        ) {
            errors.push(e);
        }
        if let Some(e) = check_finite_in_range(
            "min_angular_variance_ratio",
            self.min_angular_variance_ratio,
            0.0,
            1.0,
            "set min_angular_variance_ratio to a value in [0, 1), e.g. 1e-4 (0.0 disables the floor)",
        ) {
            errors.push(e);
        }
        if let Some(e) = check_finite_nonneg(
            "model_noise",
            self.model_noise,
            "set model_noise to a non-negative angle, e.g. \"2 arcsec\" (0 trusts the two-body model exactly)",
        ) {
            errors.push(e);
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}
