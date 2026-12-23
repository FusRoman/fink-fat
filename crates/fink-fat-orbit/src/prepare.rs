//! Astrometric uncertainties of the observations of a fit.
//!
//! A fit weighs each observation by `1/σ²`, so the uncertainties decide the
//! result as much as the positions. Before a fit they go through two steps,
//! always in this order:
//!
//! 1. **error model floor** ([`photom::observer::error_model::model_errors_applied`]):
//!    each σ becomes the larger of the reported one and the model's floor
//!    for the observatory (e.g. 0.09″ in RA and 0.06″ in Dec for Rubin
//!    under [`ObsErrorModel::LSST`]);
//! 2. **batch correction** ([`photom::observer::error_model::batch_rms_corrected`]):
//!    observations of the object taken by one observatory within `gap_max`
//!    days of each other share their systematic errors, so their σ are
//!    inflated by √n (n detections in the batch).
//!
//! [`ErrorModel`] holds what both steps need, the model table read once, and
//! applies them to copies of any observations, whatever dataset they come
//! from.

use photom::observation_dataset::observation::Observation;
use photom::observer::error_model::{
    ErrorModelData, ObsErrorModel, batch_rms_corrected, model_errors_applied,
};

use crate::error::OrbitError;

/// Default batch window of the correction: 8 hours, as Outfit's Gauss
/// (`GaussParams::preparation.gap_max`).
pub const DEFAULT_GAP_MAX_DAYS: f64 = 8.0 / 24.0;

/// An astrometric error model, ready to prepare the observations of fits.
///
/// Built once (it parses the model's bundled table) and shared, read-only,
/// by every fit.
#[derive(Debug, Clone)]
pub struct ErrorModel {
    model: ObsErrorModel,
    table: ErrorModelData,
    gap_max_days: f64,
}

impl ErrorModel {
    /// Load the table of `model`.
    ///
    /// # Arguments
    ///
    /// - `model` — the error model (floors per observatory, batch factor).
    /// - `gap_max_days` — longest gap between two consecutive observations
    ///   of one batch, in days (see [`DEFAULT_GAP_MAX_DAYS`]).
    ///
    /// # Errors
    ///
    /// [`OrbitError::ErrorModel`] if the bundled table does not parse.
    pub fn new(model: ObsErrorModel, gap_max_days: f64) -> Result<Self, OrbitError> {
        let table = model
            .read_error_model_file()
            .map_err(|e| OrbitError::ErrorModel {
                model,
                message: e.to_string(),
            })?;
        Ok(Self {
            model,
            table,
            gap_max_days,
        })
    }

    /// The error model.
    pub fn model(&self) -> ObsErrorModel {
        self.model
    }

    /// The batch window, in days.
    pub fn gap_max_days(&self) -> f64 {
        self.gap_max_days
    }

    /// Copies of `observations` with the model floor, then the batch
    /// correction, applied to their uncertainties.
    ///
    /// # Arguments
    ///
    /// - `observations` — the observations of **one** object (the batches
    ///   are formed among them), in any order and from any datasets.
    ///
    /// # Returns
    ///
    /// The prepared copies, in the order of `observations`; positions,
    /// epochs, ids and observers are unchanged.
    pub fn prepare(&self, observations: &[&Observation]) -> Vec<Observation> {
        let floored = model_errors_applied(observations, &self.table);
        let floored: Vec<&Observation> = floored.iter().collect();
        batch_rms_corrected(&floored, self.model, self.gap_max_days)
    }
}

#[cfg(test)]
mod tests {
    use photom::{
        coordinates::equatorial::EquCoord,
        observation_dataset::{ObsDataset, observation::ObservationInput},
        observer::dataset::ObserverId,
        photometry::{Filter, Photometry},
    };
    use proptest::prelude::*;

    use super::*;

    const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);
    /// The LSST floors of Rubin (X05), in arcsec, as the model's table
    /// stores them (`f32`): their rounding is far above the tolerance of the
    /// tests.
    const FLOOR_RA: f32 = 0.09;
    const FLOOR_DEC: f32 = 0.06;

    fn rubin_obs(id: u64, mjd_tt: f64, error: f64) -> ObservationInput {
        ObservationInput {
            id,
            equ_coord: EquCoord::new(1.0, error, 0.2, error),
            photometry: Photometry {
                magnitude: 20.0,
                error: 0.1,
                filter: Filter::String("r".into()),
            },
            mjd_tt,
            observer: Some(ObserverId::MpcCode(*b"X05")),
        }
    }

    fn dataset(inputs: Vec<ObservationInput>) -> ObsDataset {
        ObsDataset::empty().push_observation(inputs).unwrap().0
    }

    #[test]
    fn a_lone_detection_gets_the_model_floor() {
        let ds = dataset(vec![rubin_obs(0, 60000.0, 1e-9)]);
        let observations: Vec<&Observation> = ds.iter_observations().collect();
        let model = ErrorModel::new(ObsErrorModel::LSST, DEFAULT_GAP_MAX_DAYS).unwrap();

        let prepared = model.prepare(&observations);

        let floor_ra = f64::from(FLOOR_RA) * ARCSEC / 0.2_f64.cos();
        let floor_dec = f64::from(FLOOR_DEC) * ARCSEC;
        assert!((prepared[0].equ_coord().ra_error - floor_ra).abs() < 1e-15);
        assert!((prepared[0].equ_coord().dec_error - floor_dec).abs() < 1e-15);
    }

    #[test]
    fn a_batch_of_two_is_inflated_by_sqrt_two_after_the_floor() {
        let ds = dataset(vec![
            rubin_obs(0, 60000.0, 1e-9),
            rubin_obs(1, 60000.02, 1e-9),
        ]);
        let observations: Vec<&Observation> = ds.iter_observations().collect();
        let model = ErrorModel::new(ObsErrorModel::LSST, DEFAULT_GAP_MAX_DAYS).unwrap();

        let prepared = model.prepare(&observations);

        let expected = f64::from(FLOOR_DEC) * ARCSEC * 2.0_f64.sqrt();
        for p in &prepared {
            assert!((p.equ_coord().dec_error - expected).abs() < 1e-15);
        }
    }

    proptest! {
        /// The floor comes first, then the batch factor: each prepared σ is
        /// the dataset path's floored σ (`apply_model_errors`) times the
        /// observation's batch factor, and the copies keep the input order.
        #[test]
        fn prop_prepare_is_the_floor_then_the_batch_factor(
            rows in prop::collection::vec((0.0..3.0f64, 1e-9..1e-5f64), 1..=12),
        ) {
            use photom::observer::error_model::{ModelCorrection, batch_rms_factors};

            let inputs: Vec<ObservationInput> = rows
                .iter()
                .enumerate()
                .map(|(i, &(t, e))| rubin_obs(i as u64, 60000.0 + t, e))
                .collect();
            let floored = dataset(inputs.clone())
                .with_error_model(ObsErrorModel::LSST)
                .apply_model_errors();
            let ds = dataset(inputs);
            let observations: Vec<&Observation> = ds.iter_observations().collect();
            let floored_refs: Vec<&Observation> = observations
                .iter()
                .map(|o| floored.get_observation(*o.id()).unwrap())
                .collect();
            let factors = batch_rms_factors(&floored_refs, ObsErrorModel::LSST, DEFAULT_GAP_MAX_DAYS);

            let model = ErrorModel::new(ObsErrorModel::LSST, DEFAULT_GAP_MAX_DAYS).unwrap();
            let prepared = model.prepare(&observations);

            for ((p, f), factor) in prepared.iter().zip(&floored_refs).zip(&factors) {
                prop_assert_eq!(p.id(), f.id());
                prop_assert_eq!(p.equ_coord().ra_error, f.equ_coord().ra_error * factor);
                prop_assert_eq!(p.equ_coord().dec_error, f.equ_coord().dec_error * factor);
            }
        }
    }
}
