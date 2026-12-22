use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

/// One real observation replayed through the lineage's Kalman filter: the
/// state it predicted just *before* absorbing the observation (the
/// "decision" the production pipeline made), the actual observation, the
/// innovation and its χ², the search region the candidate search would
/// have queried, and the resulting posterior range state.
///
/// This is reconstructed on demand by [`replay_kalman_branch`] — the
/// database only stores each branch's *final* state, not this per-step
/// history.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct KfStep {
    /// 1-based index among the replayed observations, those after the arc
    /// the filter was started from.
    pub step: i32,
    pub obs_id: i64,
    pub epoch: f64,

    pub predicted_ra_deg: f64,
    pub predicted_dec_deg: f64,
    pub sigma_pred_ra_arcsec: f64,
    pub sigma_pred_dec_arcsec: f64,

    pub observed_ra_deg: f64,
    pub observed_dec_deg: f64,
    pub sigma_obs_ra_arcsec: f64,
    pub sigma_obs_dec_arcsec: f64,

    pub residual_ra_arcsec: f64,
    pub residual_dec_arcsec: f64,
    /// Angular separation between predicted and observed sky position.
    pub separation_arcsec: f64,
    /// Normalized Innovation Squared (χ², 2 d.o.f.) of the observation
    /// against the filter's *prediction*, before the update: the statistic
    /// the association gate tests.
    pub nis: f64,
    /// Log of the predictive likelihood `N(z; μ, S)` of the observation. A
    /// proxy for the production `cumulative_llr` (which additionally scores
    /// against a clutter background and photometry) — useful to spot which
    /// points drove the fit, not a reproduction of the stored LLR value.
    pub log_likelihood: f64,

    pub posterior_rho_au: f64,
    pub sigma_rho_au: f64,
    pub posterior_rho_dot_au_per_day: f64,
    pub sigma_rho_dot_au_per_day: f64,

    /// Radius of the search region (the "error box" the production
    /// candidate search would have queried before absorbing this
    /// observation).
    pub search_region_radius_arcsec: f64,
}

/// Outcome of a replay: the steps successfully processed, plus (if the
/// filter could not be started, or stopped on an observation) a message
/// explaining where and why. `truncated_at` being `Some` is not a request
/// failure: `steps` still holds everything processed before the stop.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayResult {
    pub steps: Vec<KfStep>,
    pub truncated_at: Option<String>,
}

/// Consecutive real observations closer than this are treated as a single
/// epoch — mirrors `fink-fat-eval`'s `dedupe_by_epoch`, guarding against a
/// near-singular innovation covariance from a near-zero Δt.
#[cfg(feature = "server")]
const DEDUPE_TOLERANCE_DAYS: f64 = 1e-6;

/// Replay the lineage's best branch through its Kalman filter, real
/// observation by real observation. The filter is started the way the
/// seeding starts it — a Gauss orbit fitted to every detection of the
/// branch's first nights
/// ([`filter_from_first_nights`](fink_fat_engine::topocentric_kf::lineage_filter::from_arc::filter_from_first_nights))
/// — then each later observation is predicted, scored and absorbed with the
/// engine's own [`LineageFilter`](fink_fat_engine::topocentric_kf::lineage_filter::LineageFilter)
/// (see [`step::replay_step`]).
#[server]
pub async fn replay_kalman_branch(
    lineage_designation: String,
) -> Result<ReplayResult, ServerFnError> {
    use fink_fat_engine::topocentric_kf::lineage_filter::from_arc::{
        filter_from_first_nights, ArcOrbitDetermination, ARC_NIGHTS,
    };
    use outfit::Gauss;
    use photom::{
        coordinates::equatorial::EquCoord,
        observation_dataset::{observation::ObservationInput, ObsDataset},
        observer::dataset::ObserverId,
        photometry::{Filter, Photometry},
        NightId,
    };

    use std::collections::{HashMap, HashSet};

    use crate::{
        get_engine_config, get_kalman_context, get_observatories,
        lineage_page::observations_table::{fetch_branch_observations, ObservationRow},
        orbit_fit::run::resolve_best_branch_id,
    };

    fn mpc_code(code: &str) -> Result<[u8; 3], ServerFnError> {
        code.as_bytes()
            .try_into()
            .map_err(|_| ServerFnError::new(format!("invalid MPC observatory code {code:?}")))
    }

    // The best branch and its observations, through the same plain
    // (non-`#[server]`) helpers as the lineage page — calling the
    // `get_lineage_observations` server function from here would round-trip
    // through the client (de)serialization path, which corrupted large
    // `i64` observation ids.
    let branch_id = resolve_best_branch_id(&lineage_designation)
        .await
        .map_err(ServerFnError::new)?;
    let mut observations: Vec<ObservationRow> = match branch_id {
        Some(branch_id) => fetch_branch_observations(branch_id)
            .await
            .map_err(|e| ServerFnError::new(e.to_string()))?,
        None => Vec::new(),
    };
    observations.sort_by(|a, b| a.mjd_tt.total_cmp(&b.mjd_tt));
    observations.dedup_by(|a, b| (a.mjd_tt - b.mjd_tt).abs() < DEDUPE_TOLERANCE_DAYS);

    if observations.is_empty() {
        return Ok(ReplayResult {
            steps: Vec::new(),
            truncated_at: None,
        });
    }

    // Resolve each distinct observatory once against our own pre-fetched MPC
    // lookup table (`get_observatories`), rather than letting `ObsDataset`
    // resolve `ObserverId::MpcCode` lazily on first use — that lazy path
    // silently returns "no observer" (`OutfitError::ObserverIdIsNone`) if
    // its own fetch fails, which is much harder to diagnose than a clear
    // error here.
    let observatories = get_observatories().await;
    let mut dataset = ObsDataset::empty();
    let mut observer_ids: HashMap<[u8; 3], ObserverId> = HashMap::new();
    for code in observations
        .iter()
        .map(|o| mpc_code(&o.mpc_code_obs))
        .collect::<Result<HashSet<_>, _>>()?
    {
        let observer = observatories.get(&code).ok_or_else(|| {
            ServerFnError::new(format!(
                "MPC observatory code {:?} not found in the observatory list",
                std::str::from_utf8(&code).unwrap_or("?")
            ))
        })?;
        let (new_dataset, id) = dataset.push_observer(observer.clone());
        dataset = new_dataset;
        observer_ids.insert(code, id);
    }

    let mut inputs = Vec::with_capacity(observations.len());
    for obs in &observations {
        let code = mpc_code(&obs.mpc_code_obs)?;
        inputs.push(ObservationInput::new(
            obs.id as u64,
            EquCoord::new(obs.ra, obs.ra_err, obs.dec, obs.dec_err),
            Photometry {
                magnitude: obs.magnitude,
                error: obs.mag_err,
                filter: Filter::Int(obs.filter as u32),
            },
            obs.mjd_tt,
            Some(observer_ids[&code]),
        ));
    }

    let (obs_dataset, _) = dataset
        .push_observation(inputs)
        .map_err(|e| ServerFnError::new(e.to_string()))?;

    let trajectory: Vec<_> = observations
        .iter()
        .map(|row| {
            obs_dataset
                .get_observation(row.id as u64)
                .expect("observation was just inserted under this id")
                .clone()
        })
        .collect();
    let night_of: HashMap<u64, NightId> = observations
        .iter()
        .filter_map(|row| Some((row.id as u64, NightId(u32::try_from(row.night_id).ok()?))))
        .collect();

    let engine_config = get_engine_config().await;
    let kalman_context = get_kalman_context().await;
    let iod = &engine_config.seeding.iod;
    let error_model = iod
        .build_error_model()
        .map_err(|e| ServerFnError::new(e.to_string()))?;

    let arc = match filter_from_first_nights(
        &trajectory,
        |observation| night_of.get(observation.id()).copied(),
        ArcOrbitDetermination {
            gauss: &Gauss::default(),
            error_model: &error_model,
            iod,
        },
        kalman_context,
        &engine_config.lineage_filter,
    ) {
        Ok(arc) => arc,
        Err(error) => {
            return Ok(ReplayResult {
                steps: Vec::new(),
                truncated_at: Some(format!(
                    "no filter could be started from the first {ARC_NIGHTS} nights: {error}"
                )),
            })
        }
    };

    let total_steps = observations.len() - arc.n_arc_detections;
    let mut filter = arc.filter;
    let mut steps = Vec::with_capacity(total_steps);
    let mut truncated_at: Option<String> = None;

    for (index, (obs_row, observation)) in observations
        .iter()
        .zip(&trajectory)
        .skip(arc.n_arc_detections)
        .enumerate()
    {
        // A failure on one observation truncates the replay rather than
        // failing the whole request.
        let outcome = obs_dataset
            .get_observer(*observation.id())
            .ok_or_else(|| "the observation has no observer".to_string())
            .and_then(|observer| {
                kalman_context
                    .get_ephem()
                    .helio_observer_state(observer, obs_row.mjd_tt)
                    .map_err(|e| e.to_string())
            })
            .and_then(|helio| {
                step::replay_step(
                    &filter,
                    step::StepInput {
                        step: index as i32 + 1,
                        row: obs_row,
                        observation,
                        r_obs: helio.helio_cart_pos,
                        v_obs: helio.helio_cart_vel,
                    },
                    &engine_config.advance_params,
                )
            });

        match outcome {
            Ok((step, updated)) => {
                steps.push(step);
                filter = updated;
            }
            Err(message) => {
                truncated_at = Some(format!(
                    "stopped after {}/{total_steps} observations: {message}",
                    steps.len(),
                ));
                break;
            }
        }
    }

    Ok(ReplayResult {
        steps,
        truncated_at,
    })
}

/// One step of the replay, free of I/O: everything the server function
/// resolved (observation, observer state) comes in as arguments.
#[cfg(feature = "server")]
mod step {
    use fink_fat_engine::{
        engine_config::night_advance_params::NightAdvanceParams,
        topocentric_kf::{
            lineage_filter::{LineageFilter, Rejection},
            single_kalman::update::wrap_angle,
        },
    };
    use nalgebra::Vector3;
    use outfit::constants::RAD2ARC;
    use photom::observation_dataset::observation::Observation;

    use super::KfStep;
    use crate::lineage_page::observations_table::ObservationRow;

    /// The observation a [`replay_step`] absorbs, with the observer state
    /// at its epoch.
    pub(super) struct StepInput<'a> {
        /// 1-based index of the step, see [`KfStep::step`].
        pub step: i32,
        /// The observation as stored in the database (radians, MJD TT).
        pub row: &'a ObservationRow,
        /// The same observation, as the engine reads it.
        pub observation: &'a Observation,
        /// Heliocentric observer position (AU, ecliptic J2000).
        pub r_obs: Vector3<f64>,
        /// Heliocentric observer velocity (AU/day, ecliptic J2000).
        pub v_obs: Vector3<f64>,
    }

    /// Predict `filter` to the observation's epoch, measure the observation
    /// against that prediction, then absorb it — the same calls the
    /// production extension makes
    /// ([`LineageFilter::predict_to`], [`LineageFilter::search_region`],
    /// [`LineageFilter::branch_with`]).
    ///
    /// # Returns
    ///
    /// The step's diagnostics and the filter after the update.
    ///
    /// # Errors
    ///
    /// A message when the prediction fails, the innovation covariance is
    /// singular, or the observation is gated out or fails to update.
    pub(super) fn replay_step<'s, 'c>(
        filter: &LineageFilter<'s, 'c>,
        input: StepInput<'_>,
        advance_params: &NightAdvanceParams,
    ) -> Result<(KfStep, LineageFilter<'s, 'c>), String> {
        let StepInput {
            step,
            row,
            observation,
            r_obs,
            v_obs,
        } = input;

        let predicted = filter
            .predict_to(row.mjd_tt, r_obs, v_obs)
            .map_err(|e| format!("prediction failed: {e:?}"))?;
        let equ_pred = predicted.kf().to_equ_coord();
        let sigma_sky = predicted.kf().sky_covariance();
        let region = predicted
            .search_region(
                advance_params.obs_noise.into(),
                advance_params.radius_strategy,
            )
            .ok_or("the predicted sky covariance is not positive definite")?;
        let nis = predicted
            .normalized_innovation_squared(observation)
            .ok_or("the innovation covariance is singular")?;
        let log_likelihood = predicted
            .predictive_likelihood(observation)
            .max(f64::MIN_POSITIVE)
            .ln();

        let residual_ra = wrap_angle(row.ra - equ_pred.ra);
        let residual_dec = row.dec - equ_pred.dec;
        let separation_rad = (residual_ra * equ_pred.dec.cos()).hypot(residual_dec);

        let (updated, _) =
            predicted
                .branch_with(observation)
                .map_err(|rejection| match rejection {
                    Rejection::Gated { d2 } => format!("gated out (d² = {d2:.2})"),
                    Rejection::Failed => "the measurement update failed".to_string(),
                })?;
        let posterior = updated.kf();

        let kf_step = KfStep {
            step,
            obs_id: row.id,
            epoch: row.mjd_tt,

            predicted_ra_deg: equ_pred.ra.to_degrees(),
            predicted_dec_deg: equ_pred.dec.to_degrees(),
            sigma_pred_ra_arcsec: sigma_sky[(0, 0)].max(0.0).sqrt() * RAD2ARC,
            sigma_pred_dec_arcsec: sigma_sky[(1, 1)].max(0.0).sqrt() * RAD2ARC,

            observed_ra_deg: row.ra.to_degrees(),
            observed_dec_deg: row.dec.to_degrees(),
            sigma_obs_ra_arcsec: row.ra_err * RAD2ARC,
            sigma_obs_dec_arcsec: row.dec_err * RAD2ARC,

            residual_ra_arcsec: residual_ra * RAD2ARC,
            residual_dec_arcsec: residual_dec * RAD2ARC,
            separation_arcsec: separation_rad * RAD2ARC,
            nis,
            log_likelihood,

            posterior_rho_au: posterior.state[4],
            sigma_rho_au: posterior.covariance[(4, 4)].max(0.0).sqrt(),
            posterior_rho_dot_au_per_day: posterior.state[5],
            sigma_rho_dot_au_per_day: posterior.covariance[(5, 5)].max(0.0).sqrt(),

            search_region_radius_arcsec: region.radius_rad * RAD2ARC,
        };
        Ok((kf_step, updated))
    }
}
