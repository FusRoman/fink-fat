//! Running a fit, and the shape of what comes out of it.
//!
//! Both fit paths — the single-lineage page and the bulk job — go through
//! [`fit_seedless`] / [`fit_from_seed`] and receive a [`FitProduct`]. That is
//! the point of this module: the two paths have twice drifted apart on
//! differences invisible from the outside (a missing trajectory index that
//! silently disabled the batch-RMS correction, then a stray RNG draw that
//! changed which Gauss solution seeded the correction), each time making the
//! same branch converge on one path and diverge on the other.

use serde::{Deserialize, Serialize};

#[cfg(feature = "server")]
use fink_fat_orbit::{GaussFit, ObserverGeometry, OrbitFit};
#[cfg(feature = "server")]
use outfit::differential_orbit_correction::{
    DifferentialCorrectionConfig, DifferentialCorrectionOutput, ObsSelection,
};
#[cfg(feature = "server")]
use photom::observation_dataset::observation::Observation;

#[cfg(feature = "server")]
use super::params::FIT_RNG_SEED;

/// How a stored fit was actually obtained — the `orbit_fits.fit_method`
/// column. Defined in the shared `fink-fat-types` crate (the `fink-fat
/// submit` CLI's eligibility check needs it too, for
/// [`crate::homepage::quality_tier::assign_quality_tier`]'s cascade) and
/// re-exported here under its original path.
pub use fink_fat_types::quality_tier::FitMethod;

/// Above this normalised RMS a numerically-finished fit is not considered
/// converged — a least-squares solution whose residuals are ten times their
/// own uncertainties has not really fitted anything.
pub const MAX_CONVERGED_RMS: f64 = 10.0;

/// Whether a fit is worth calling converged, for `orbit_fits.converged`.
///
/// # Arguments
///
/// - `fit_method` — [`FitMethod::IodOnly`] never counts: the correction
///   diverged and the orbit is the preliminary Gauss estimate.
/// - `normalised_rms` — the fit's own RMS, which must be finite and below
///   [`MAX_CONVERGED_RMS`].
pub fn is_converged(fit_method: FitMethod, normalised_rms: f64) -> bool {
    fit_method == FitMethod::DifferentialCorrection
        && normalised_rms.is_finite()
        && normalised_rms < MAX_CONVERGED_RMS
}

/// One Keplerian orbital element with its 1-sigma uncertainty (`None` when the
/// covariance wasn't propagated, e.g. an IOD-only orbit).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeplerianView {
    pub semi_major_axis_au: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub ascending_node_longitude_deg: f64,
    pub periapsis_argument_deg: f64,
    pub mean_anomaly_deg: f64,

    pub sigma_semi_major_axis_au: Option<f64>,
    pub sigma_eccentricity: Option<f64>,
    pub sigma_inclination_deg: Option<f64>,
    pub sigma_ascending_node_longitude_deg: Option<f64>,
    pub sigma_periapsis_argument_deg: Option<f64>,
    pub sigma_mean_anomaly_deg: Option<f64>,
}

/// Whether an observation still took part in the final iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObsSelectionView {
    Kept,
    Rejected,
}

/// One observation's contribution to the fit, as stored in
/// `orbit_fits.residuals` and plotted by the fit page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObsResidual {
    pub obs_id: i64,
    pub mjd_tt: f64,
    pub residual_ra_arcsec: f64,
    pub residual_dec_arcsec: f64,
    pub chi: f64,
    pub selection: ObsSelectionView,
}

/// Everything a finished fit contributes to storage and display, whichever
/// path produced it and whichever way it ended.
#[cfg(feature = "server")]
pub struct FitProduct {
    pub fit_method: FitMethod,
    pub elements: outfit::EquinoctialElements,
    pub keplerian: KeplerianView,
    /// Flattened covariance matrix; empty for an orbit that carries none.
    pub covariance: Vec<f64>,
    pub normalised_rms: f64,
    pub total_newton_iterations: usize,
    pub num_measurements: usize,
    pub n_observations_used: usize,
    pub n_observations_rejected: usize,
    /// Empty unless the fit ran with [`Diagnostics::Full`].
    pub residuals: Vec<ObsResidual>,
}

#[cfg(feature = "server")]
impl FitProduct {
    /// See [`is_converged`].
    pub fn converged(&self) -> bool {
        is_converged(self.fit_method, self.normalised_rms)
    }

    /// Builds a product from a Gauss orbit alone: the correction failed and
    /// the orbit is the preliminary estimate ([`FitMethod::IodOnly`]).
    ///
    /// # Arguments
    ///
    /// - `gauss` — the Gauss orbit and its RMS.
    /// - `n_observations` — how many observations were submitted, all
    ///   reported as used (Gauss rejects none).
    ///
    /// # Errors
    ///
    /// An orbit that converts to neither equinoctial nor Keplerian elements —
    /// a degenerate solution the caller should count as a failed fit rather
    /// than store with empty elements.
    pub fn from_gauss(gauss: &GaussFit, n_observations: usize) -> Result<Self, String> {
        let (elements, covariance) = equinoctial_with_covariance(&gauss.orbit)?;
        Ok(Self {
            fit_method: FitMethod::IodOnly,
            elements,
            keplerian: keplerian_view(&gauss.orbit)?,
            covariance,
            normalised_rms: gauss.normalized_rms,
            total_newton_iterations: 0,
            num_measurements: n_observations * 2,
            n_observations_used: n_observations,
            n_observations_rejected: 0,
            residuals: Vec::new(),
        })
    }

    /// Builds a product from a differential correction's full output, keeping
    /// the per-observation residuals and the outlier selection.
    ///
    /// # Arguments
    ///
    /// - `dc_output` — the correction's output.
    /// - `observations` — the observations it was handed, in the same order,
    ///   so each residual can be attributed to its observation.
    /// - `diagnostics` — whether to keep the per-observation residuals.
    pub fn from_dc_output(
        dc_output: DifferentialCorrectionOutput,
        observations: &[Observation],
        diagnostics: Diagnostics,
    ) -> Result<Self, String> {
        let normalised_rms = dc_output.normalised_rms;
        let residuals: Vec<ObsResidual> = observations
            .iter()
            .zip(dc_output.final_obs_fit_data.iter())
            .map(|(obs, fit_data)| ObsResidual {
                obs_id: *obs.id() as i64,
                mjd_tt: obs.mjd_tt(),
                residual_ra_arcsec: fit_data.residual_ra.to_degrees() * 3600.0,
                residual_dec_arcsec: fit_data.residual_dec.to_degrees() * 3600.0,
                chi: fit_data.chi,
                selection: if fit_data.selection == ObsSelection::Active {
                    ObsSelectionView::Kept
                } else {
                    ObsSelectionView::Rejected
                },
            })
            .filter(|_| diagnostics == Diagnostics::Full)
            .collect();

        let n_observations_used = dc_output
            .final_obs_fit_data
            .iter()
            .filter(|o| o.selection == ObsSelection::Active)
            .count();
        let n_observations_rejected = dc_output.final_obs_fit_data.len() - n_observations_used;
        let total_newton_iterations = dc_output.total_newton_iterations;
        let num_measurements = dc_output.num_measurements;
        let elements = dc_output.elements.clone();
        let covariance: Vec<f64> = dc_output.uncertainty.covariance.iter().copied().collect();
        // `outfit`'s own conversion, so the Keplerian 1-sigmas are derived from
        // the correction's covariance the way the crate intends.
        let orbit: outfit::OrbitalElements = dc_output.into();

        Ok(Self {
            fit_method: FitMethod::DifferentialCorrection,
            elements,
            keplerian: keplerian_view(&orbit)?,
            covariance,
            normalised_rms,
            total_newton_iterations,
            num_measurements,
            n_observations_used,
            n_observations_rejected,
            residuals,
        })
    }
}

/// Whether a fit keeps its per-observation residuals.
#[cfg(feature = "server")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diagnostics {
    /// Keep the residuals and outlier selection of every observation (what
    /// the single-lineage page plots).
    Full,
    /// Orbit and RMS only: the bulk fit does not store per-observation rows
    /// for every eligible branch.
    Skip,
}

/// The seed of the Monte-Carlo generator of a branch's Gauss IOD.
///
/// Fitting the same branch twice only gives the same orbit because both runs
/// draw from this exact stream — and a single-lineage fit only reproduces the
/// bulk row for that branch because both call this same function. See
/// [`FIT_RNG_SEED`].
#[cfg(feature = "server")]
pub fn branch_seed(branch_id: i64) -> u64 {
    FIT_RNG_SEED ^ super::dataset::traj_id(branch_id).stable_hash()
}

/// Fits a branch from scratch: Gauss IOD for the starting orbit, then the
/// differential correction ([`fink_fat_orbit::fit_seedless`]).
///
/// # Arguments
///
/// - `observations` — the branch's observations, already error-corrected
///   (`super::dataset::apply_error_model`).
/// - `geometry` — the observer geometry of the same observations.
/// - `gauss` — the configured Gauss method.
/// - `branch_id` — picks the Monte-Carlo stream, see [`branch_seed`].
/// - `diagnostics` — whether to keep the per-observation residuals.
///
/// # Returns
///
/// A [`FitProduct`], tagged [`FitMethod::IodOnly`] when the correction failed
/// and the Gauss orbit is all there is.
///
/// # Errors
///
/// The Gauss IOD itself failing (no viable orbit, no feasible triplet), or the
/// resulting orbit not converting to equinoctial/Keplerian elements.
#[cfg(feature = "server")]
#[allow(clippy::too_many_arguments)]
pub fn fit_seedless(
    observations: &[Observation],
    geometry: &ObserverGeometry,
    jpl: &outfit::JPLEphem,
    gauss: &outfit::Gauss,
    dc_config: &DifferentialCorrectionConfig,
    branch_id: i64,
    diagnostics: Diagnostics,
) -> Result<FitProduct, String> {
    let refs: Vec<&Observation> = observations.iter().collect();
    let fit = fink_fat_orbit::fit_seedless(
        &refs,
        gauss,
        dc_config,
        geometry,
        jpl,
        branch_seed(branch_id),
    )
    .map_err(|e| e.to_string())?;
    match fit {
        OrbitFit::Corrected { correction, .. } => {
            FitProduct::from_dc_output(*correction, observations, diagnostics)
        }
        OrbitFit::GaussOnly { gauss, .. } => FitProduct::from_gauss(&gauss, observations.len()),
    }
}

/// Fits a branch starting from an orbit the caller already has — the
/// single-lineage page's "refine the current Kalman estimate" mode.
///
/// Unlike [`fit_seedless`] there is no Gauss fallback to land on: a diverging
/// correction is an error, since the only other orbit available is the one the
/// caller passed in.
///
/// # Arguments
///
/// - `observations` / `geometry` — as in [`fit_seedless`].
/// - `seed` — the starting orbit.
///
/// # Errors
///
/// The correction diverging, stagnating or failing to invert its normal matrix.
#[cfg(feature = "server")]
pub fn fit_from_seed(
    observations: &[Observation],
    geometry: &ObserverGeometry,
    jpl: &outfit::JPLEphem,
    dc_config: &DifferentialCorrectionConfig,
    seed: &outfit::EquinoctialElements,
) -> Result<FitProduct, String> {
    let refs: Vec<&Observation> = observations.iter().collect();
    let dc_output = fink_fat_orbit::fit_from_elements(&refs, seed, dc_config, geometry, jpl)
        .map_err(|e| e.to_string())?;
    FitProduct::from_dc_output(dc_output, observations, Diagnostics::Full)
}

/// [`fink_fat_orbit::to_equinoctial`], with the error as a display string.
#[cfg(feature = "server")]
pub fn to_equinoctial(
    orbit: outfit::OrbitalElements,
) -> Result<outfit::EquinoctialElements, String> {
    fink_fat_orbit::to_equinoctial(&orbit).map_err(|e| e.to_string())
}

/// [`fink_fat_orbit::to_keplerian`], with the error as a display string.
#[cfg(feature = "server")]
pub fn to_keplerian(orbit: outfit::OrbitalElements) -> Result<outfit::KeplerianElements, String> {
    fink_fat_orbit::to_keplerian(&orbit).map_err(|e| e.to_string())
}

/// Splits orbital elements into their equinoctial form and a flattened
/// covariance matrix (empty when the orbit carries none, as an IOD orbit does).
#[cfg(feature = "server")]
fn equinoctial_with_covariance(
    orbit: &outfit::OrbitalElements,
) -> Result<(outfit::EquinoctialElements, Vec<f64>), String> {
    match orbit.to_equinoctial().map_err(|e| e.to_string())? {
        outfit::OrbitalElements::Equinoctial {
            elements,
            covariance,
            ..
        } => Ok((
            elements,
            covariance
                .map(|c| c.matrix.iter().copied().collect())
                .unwrap_or_default(),
        )),
        _ => Err("expected equinoctial orbital elements after conversion".to_string()),
    }
}

/// The display/storage view of an orbit's Keplerian elements, with 1-sigma
/// uncertainties when the orbit carries a covariance.
#[cfg(feature = "server")]
fn keplerian_view(orbit: &outfit::OrbitalElements) -> Result<KeplerianView, String> {
    let (elements, uncertainty) = match orbit.to_keplerian().map_err(|e| e.to_string())? {
        outfit::OrbitalElements::Keplerian {
            elements,
            uncertainty,
            ..
        } => (elements, uncertainty),
        _ => return Err("expected Keplerian orbital elements after conversion".to_string()),
    };
    let uncertainty = uncertainty.as_ref();

    Ok(KeplerianView {
        semi_major_axis_au: elements.semi_major_axis,
        eccentricity: elements.eccentricity,
        inclination_deg: elements.inclination.to_degrees(),
        ascending_node_longitude_deg: elements.ascending_node_longitude.to_degrees(),
        periapsis_argument_deg: elements.periapsis_argument.to_degrees(),
        mean_anomaly_deg: elements.mean_anomaly.to_degrees(),
        sigma_semi_major_axis_au: uncertainty.map(|u| u.semi_major_axis),
        sigma_eccentricity: uncertainty.map(|u| u.eccentricity),
        sigma_inclination_deg: uncertainty.map(|u| u.inclination.to_degrees()),
        sigma_ascending_node_longitude_deg: uncertainty
            .map(|u| u.ascending_node_longitude.to_degrees()),
        sigma_periapsis_argument_deg: uncertainty.map(|u| u.periapsis_argument.to_degrees()),
        sigma_mean_anomaly_deg: uncertainty.map(|u| u.mean_anomaly.to_degrees()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_method_column_round_trips() {
        for method in [FitMethod::DifferentialCorrection, FitMethod::IodOnly] {
            assert_eq!(FitMethod::from_column(method.as_column()), method);
        }
    }

    #[test]
    fn unknown_fit_method_reads_as_iod_only() {
        assert_eq!(FitMethod::from_column("something_else"), FitMethod::IodOnly);
    }

    #[test]
    fn iod_only_is_never_converged() {
        assert!(!is_converged(FitMethod::IodOnly, 0.5));
    }

    #[test]
    fn converged_requires_a_finite_rms_under_the_cap() {
        assert!(is_converged(FitMethod::DifferentialCorrection, 0.5));
        assert!(!is_converged(
            FitMethod::DifferentialCorrection,
            MAX_CONVERGED_RMS
        ));
        assert!(!is_converged(FitMethod::DifferentialCorrection, f64::NAN));
        assert!(!is_converged(
            FitMethod::DifferentialCorrection,
            f64::INFINITY
        ));
    }

    #[cfg(feature = "server")]
    #[test]
    fn branch_seed_is_deterministic_per_branch() {
        assert_eq!(branch_seed(1661353), branch_seed(1661353));
        assert_ne!(branch_seed(1661353), branch_seed(1661354));
    }
}
