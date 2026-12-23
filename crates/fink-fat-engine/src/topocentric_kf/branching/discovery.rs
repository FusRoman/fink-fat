//! New lineages from the observations no existing lineage claimed.
//!
//! [`orchestrate`](super::orchestrate) only ever *advances* lineages that
//! already exist. This step adds the new ones: the night's leftover
//! observations go to the seeding
//! ([`SeedingState::close_night`]), which links them into tracklets,
//! links those to the tracklets of the earlier nights and fits the
//! three-night chains completed tonight; each orbit it returns starts a
//! lineage filter run through the chain's detections, and that filter a new
//! lineage.
//!
//! A filter that cannot start (unbound orbit, failed propagation, a
//! detection of the chain out of the gate) starts no lineage; the seeding
//! has already consumed the chain's tracklets.

use photom::{NightId, observation_dataset::observation::Observation};
use rayon::prelude::*;

use crate::{
    engine_config::{kalman_context::KalmanContext, main_config::EngineConfig},
    error::EngineError,
    logging::LogTarget,
    seeding::{SeedingContext, SeedingReport, SeedingState},
    topocentric_kf::{
        branching::{Branch, IdCounters},
        lineage_filter::{
            LineageFilter,
            from_orbit::{ArcDetection, FromOrbitError, filter_from_orbit},
        },
    },
};

/// Structured log events of the discovery of new lineages. See
/// [`crate::logging`] for the `.emit()` pattern.
pub enum DiscoveryEvent {
    /// The counts of one night's seeding and lineage starts.
    Summary {
        /// The seeding's counts.
        report: Box<SeedingReport>,
        /// Lineages started.
        n_new_lineages: usize,
        /// Orbits whose filter could not start (unbound orbit, failed
        /// propagation, detection out of the gate).
        n_start_failures: usize,
    },
    /// The night has no identifier: nothing is seeded.
    NoNightId,
}

crate::impl_log_target!(
    DiscoveryEvent,
    "discovery",
    "Seeding brand-new lineages from observations no existing lineage claimed",
    [tracing::Level::INFO, tracing::Level::WARN]
);

impl DiscoveryEvent {
    /// Emit the event.
    pub fn emit(&self) {
        match self {
            DiscoveryEvent::Summary {
                report,
                n_new_lineages,
                n_start_failures,
            } => tracing::info!(
                target: DiscoveryEvent::TARGET,
                night = report.night.0,
                leftovers = report.intra_night.detections,
                tracklets = report.intra_night.first_pass_tracklets
                    + report.intra_night.second_pass_tracklets,
                seeds = report.inter_night.seeds,
                links = report.links,
                chains = report.iod.chains,
                no_orbit = report.iod.no_orbit,
                rms_cut = report.iod.rms_cut,
                conflicts = report.iod.conflicts,
                orbits = report.iod.orbits,
                evicted = report.eviction.evicted,
                never_linked = report.eviction.never_linked,
                tracklets_held = report.tracklets_held,
                n_new_lineages,
                n_start_failures,
                "Discovery: seeding summary"
            ),
            DiscoveryEvent::NoNightId => tracing::warn!(
                target: DiscoveryEvent::TARGET,
                "Discovery: the night has no identifier, no new lineage is seeded"
            ),
        }
    }
}

/// Seed the night's new lineages.
///
/// # Arguments
/// * `leftovers` – The night's observations no surviving branch claimed,
///   in any order.
/// * `night_id` – The night; without one nothing is seeded (the seeding's
///   window is indexed by night).
/// * `seeding`, `seeding_context` – The seeding's state and read-only
///   context.
/// * `kalman_context`, `engine_config` – The Kalman context (ephemerides
///   included) and the filter settings of the new lineages.
/// * `ids` – The id counters; advanced by one `lineage_id` and one
///   `branch_id` per new lineage.
/// * `current_step` – Current night index; each new lineage's
///   `last_real_update_step`.
///
/// # Returns
/// One branch per new lineage, by increasing RMS of its orbit.
///
/// # Errors
/// [`EngineError::Seeding`] when the seeding fails (see
/// [`SeedingState::close_night`]).
#[allow(clippy::too_many_arguments)]
pub fn seed_new_lineages<'state_lf, 'filter_config>(
    leftovers: &[&Observation],
    night_id: Option<NightId>,
    seeding: &mut SeedingState,
    seeding_context: &SeedingContext,
    kalman_context: &'state_lf KalmanContext,
    engine_config: &'filter_config EngineConfig,
    ids: &mut IdCounters,
    current_step: usize,
) -> Result<Vec<Branch<'state_lf, 'filter_config>>, EngineError> {
    let Some(night_id) = night_id else {
        DiscoveryEvent::NoNightId.emit();
        return Ok(Vec::new());
    };
    let seeds = seeding.close_night(
        seeding_context,
        kalman_context.get_ephem(),
        night_id,
        leftovers,
    )?;
    let config = &engine_config.lineage_filter;
    let prior = &seeding_context.config().iod.lineage_prior;
    let started: Vec<Result<LineageFilter<'_, '_>, FromOrbitError>> = seeds
        .orbits
        .par_iter()
        .map(|seed| {
            let arc: Vec<ArcDetection<'_>> = seed
                .observations
                .iter()
                .zip(seed.observer_states.iter().copied())
                .collect();
            filter_from_orbit(&seed.orbit, &arc, kalman_context, config, prior)
        })
        .collect();

    // By increasing RMS, the order of the seeding's orbits.
    let mut lineages = Vec::new();
    let mut n_start_failures = 0;
    for (seed, started) in seeds.orbits.iter().zip(started) {
        let Ok(filter) = started else {
            n_start_failures += 1;
            continue;
        };
        let lineage_id = ids.next_lineage_id;
        ids.next_lineage_id += 1;
        let branch_id = ids.next_branch_id;
        ids.next_branch_id += 1;
        lineages.push(Branch::from_seed_orbit(
            filter,
            lineage_id,
            branch_id,
            current_step,
            seed.chain.tracklets().len(),
        ));
    }
    DiscoveryEvent::Summary {
        report: Box::new(seeds.report),
        n_new_lineages: lineages.len(),
        n_start_failures,
    }
    .emit();
    Ok(lineages)
}
