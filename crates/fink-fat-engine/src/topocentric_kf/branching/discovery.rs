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
//! The chain holds three tracklets only: the object's tracklets of the
//! other nights between its first and last nights would be lost for good,
//! the lineage starting after them. The filter takes them in passing
//! ([`filter_from_orbit_with_backfill`]), among the tracklets of the
//! seeding's window that no lineage started from and that lie near the
//! orbit's prediction. A tracklet goes to one lineage at most, the lowest
//! RMS first, and leaves the window.
//!
//! What the backfill cannot recover:
//! - detections that formed no tracklet: single detections, and tracks
//!   spanning less than the intra-night `min_span`, never enter the window;
//! - nights before the chain's first night: the filter only moves forward;
//! - nights older than the window (`inter_night` `max_delay`) when the
//!   chain completes: they are already evicted.
//!
//! It recovers the tracklets of the nights between the chain's tracklets
//! that the inter-night search linked elsewhere or not at all, e.g. when
//! several tracklets of the object fall within the delay and the chain
//! keeps three of them.

use std::collections::HashSet;

use fink_fat_orbit::ObserverGeometry;
use photom::{NightId, observation_dataset::observation::Observation};
use rayon::prelude::*;

use crate::{
    engine_config::{kalman_context::KalmanContext, main_config::EngineConfig},
    error::EngineError,
    logging::LogTarget,
    seeding::{
        SeedingContext, SeedingReport, SeedingState, iod::SeedOrbit, store::TrackletStore,
        tracklet::TrackletId,
    },
    topocentric_kf::{
        branching::{Branch, IdCounters},
        lineage_filter::{
            LineageFilter,
            from_orbit::{
                ArcDetection, BackfillNight, BackfilledFilter, FromOrbitError, OrbitPrior,
                filter_from_orbit_with_backfill, predicted_sky_motion,
            },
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
        /// Tracklets the new lineages took in passing, besides their
        /// chains'.
        n_backfilled_tracklets: usize,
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
                n_backfilled_tracklets,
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
                n_backfilled_tracklets,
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
    let iod = &seeding_context.config().iod;
    let starter = LineageStarter {
        store: seeding.store(),
        geometry: seeding.geometry(),
        backfill_radius: iod.backfill_radius,
        kalman_context,
        engine_config,
        prior: &iod.lineage_prior,
    };
    let no_exclusion = HashSet::new();
    let started: Vec<Result<StartedLineage<'_, '_>, FromOrbitError>> = seeds
        .orbits
        .par_iter()
        .map(|seed| starter.start(seed, &no_exclusion))
        .collect();

    // By increasing RMS: a tracklet taken by a better lineage is not
    // offered again to the next ones (rare: refit without it).
    let mut claimed: HashSet<TrackletId> = HashSet::new();
    let mut lineages = Vec::new();
    let mut n_start_failures = 0;
    for (seed, started) in seeds.orbits.iter().zip(started) {
        let started = match started {
            Ok(lineage) if lineage.taken.iter().any(|id| claimed.contains(id)) => {
                starter.start(seed, &claimed)
            }
            other => other,
        };
        let Ok(StartedLineage { filter, taken }) = started else {
            n_start_failures += 1;
            continue;
        };
        claimed.extend(taken.iter().copied());
        let lineage_id = ids.next_lineage_id;
        ids.next_lineage_id += 1;
        let branch_id = ids.next_branch_id;
        ids.next_branch_id += 1;
        let n_nights = seed.chain.tracklets().len() + taken.len();
        lineages.push(Branch::from_seed_orbit(
            filter,
            lineage_id,
            branch_id,
            current_step,
            n_nights,
        ));
    }
    let n_backfilled_tracklets = claimed.len();
    seeding.store_mut().consume(claimed);
    DiscoveryEvent::Summary {
        report: Box::new(seeds.report),
        n_new_lineages: lineages.len(),
        n_backfilled_tracklets,
        n_start_failures,
    }
    .emit();
    Ok(lineages)
}

/// What the start of a lineage from a seed orbit needs, shared by every
/// seed of the night.
struct LineageStarter<'a, 's, 'c> {
    /// The seeding's window, the seeds' tracklets already consumed.
    store: &'a TrackletStore,
    /// Observer states of every detection of `store`.
    geometry: &'a ObserverGeometry,
    /// See [`IodConfig::backfill_radius`](crate::seeding::iod::IodConfig::backfill_radius).
    backfill_radius: f64,
    /// The Kalman context of the new lineages.
    kalman_context: &'s KalmanContext,
    /// The filter settings of the new lineages.
    engine_config: &'c EngineConfig,
    /// The prior of the new lineages' filters around their orbits.
    prior: &'a OrbitPrior,
}

/// A lineage filter started from a seed orbit, and the tracklets it took
/// besides its chain's.
struct StartedLineage<'s, 'c> {
    /// The filter, at the epoch of its last detection.
    filter: LineageFilter<'s, 'c>,
    /// The tracklets taken in passing, by increasing night.
    taken: Vec<TrackletId>,
}

impl<'s, 'c> LineageStarter<'_, 's, 'c> {
    /// Start the lineage filter of `seed`: through its chain's detections,
    /// taking in passing the candidate tracklets
    /// ([`backfill_candidates`]) not in `excluded`.
    ///
    /// # Errors
    ///
    /// The [`FromOrbitError`] of [`filter_from_orbit_with_backfill`].
    fn start(
        &self,
        seed: &SeedOrbit,
        excluded: &HashSet<TrackletId>,
    ) -> Result<StartedLineage<'s, 'c>, FromOrbitError> {
        let (nights, ids) = backfill_candidates(
            seed,
            self.store,
            self.geometry,
            self.backfill_radius,
            excluded,
        );
        let arc: Vec<ArcDetection<'_>> = seed
            .observations
            .iter()
            .zip(seed.observer_states.iter().copied())
            .collect();
        let BackfilledFilter { filter, taken } = filter_from_orbit_with_backfill(
            &seed.orbit,
            &arc,
            &nights,
            self.kalman_context,
            &self.engine_config.lineage_filter,
            self.prior,
        )?;
        Ok(StartedLineage {
            filter,
            taken: taken
                .into_iter()
                .map(|(night, tracklet)| ids[night][tracklet])
                .collect(),
        })
    }
}

/// The tracklets a new lineage may take besides its chain's.
///
/// For every night of the window strictly between the chain's first and
/// last nights, its middle night excluded: the tracklets not consumed and
/// not in `excluded` whose first detection lies within `radius` of where
/// `seed`'s orbit puts the object at the night's reference epoch, widened
/// by the object's sky motion over the night. A night whose reference
/// observer state or prediction is unavailable is skipped, as is a
/// tracklet one of whose observer states is.
///
/// # Arguments
///
/// - `seed` — the seed orbit and its chain.
/// - `store`, `geometry` — the seeding's window and its observer states.
/// - `radius` — cone radius, rad; `0` gives no candidate.
/// - `excluded` — tracklets already taken by another lineage.
///
/// # Returns
///
/// The candidate nights, by increasing night, and in parallel the
/// identifiers of their tracklets, in the same order.
fn backfill_candidates<'o>(
    seed: &SeedOrbit,
    store: &'o TrackletStore,
    geometry: &ObserverGeometry,
    radius: f64,
    excluded: &HashSet<TrackletId>,
) -> (Vec<BackfillNight<'o>>, Vec<Vec<TrackletId>>) {
    let [a, b, c] = seed.chain.tracklets();
    let mut nights = Vec::new();
    let mut ids = Vec::new();
    if radius <= 0.0 {
        return (nights, ids);
    }
    for night in store.nights() {
        if night <= a.night || night >= c.night || night == b.night {
            continue;
        }
        let tracklets = store.tracklets(night);
        let Some(index) = store.index(night) else {
            continue;
        };
        let Some(reference) = index
            .reference()
            .and_then(|rank| tracklets[rank as usize].detections.first())
        else {
            continue;
        };
        let Ok(observer) = geometry.state(reference) else {
            continue;
        };
        let Ok((centre, rate)) = predicted_sky_motion(&seed.orbit, reference.mjd_tt(), &observer)
        else {
            continue;
        };
        let ranks = index.query(&centre, radius + rate * index.max_dt(), |rank| {
            let id = TrackletId { night, index: rank };
            store.state(id).is_some_and(|state| !state.consumed) && !excluded.contains(&id)
        });
        let mut candidates = BackfillNight::default();
        let mut candidate_ids = Vec::new();
        for rank in ranks {
            let tracklet = &tracklets[rank as usize];
            let detections: Option<Vec<ArcDetection<'o>>> = tracklet
                .detections
                .iter()
                .map(|detection| geometry.state(detection).ok().map(|s| (detection, s)))
                .collect();
            if let Some(detections) = detections {
                candidates.tracklets.push(detections);
                candidate_ids.push(tracklet.id);
            }
        }
        if !candidates.tracklets.is_empty() {
            nights.push(candidates);
            ids.push(candidate_ids);
        }
    }
    (nights, ids)
}
