//! Night-to-night container for the whole set of live branches — the single
//! entry point for running fink-fat's per-night loop.
//!
//! # Integration point
//!
//! Night 0 and every subsequent night are the **same call**:
//! [`BranchCollection::advance_one_night`] skips the update phase when
//! `self` is empty (nothing to propagate yet) and runs it otherwise. A
//! caller never special-cases "first night" vs. "later night":
//!
//! ```ignore
//! let seeding_context = fink_fat_io::seeding::context(&engine_config.seeding)?;
//! let mut collection = BranchCollection::empty();
//! for (night_id, night_obs) in &nights_in_order {
//!     if collection.is_night_closed(*night_id) {
//!         continue; // already advanced by a previous run
//!     }
//!     let step = collection.current_step;
//!     collection = collection.advance_one_night(
//!         night_obs,
//!         &obs_dataset,
//!         &engine_config,
//!         &kalman_context,
//!         &seeding_context,
//!         step,
//!         Some(*night_id),
//!     )?;
//! }
//! fink_fat_io::snapshot::save(&snapshot_path, &collection)?;
//! ```
//!
//! A streaming caller that receives a night visit by visit drives the same
//! pipeline through a [`NightSession`] instead.
//!
//! The snapshot of a collection, to persist it between runs, is in
//! [`snapshot`](super::snapshot).

use std::collections::HashSet;

use photom::{
    NightId,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};

use crate::{
    engine_config::{kalman_context::KalmanContext, main_config::EngineConfig},
    error::EngineError,
    logging::LogTarget,
    seeding::{SeedingContext, SeedingState},
    sky_index::healpix_binner::HealpixBinner,
    tracking::{
        ArchivedTrajectory, Branch,
        association::VisitSettings,
        lifecycle::{AppliedCommand, TrashedLineage},
        night_report::NightReport,
        observer::SiteEphemeris,
        run_id::RunId,
        session::{GateRecord, IdCounters, NightSession, OrchestrateEvent},
        visit::group_observations_into_visits,
    },
};

/// The full set of live branches tracked across nights — one entry per
/// surviving candidate association history, possibly several per original
/// lineage once ambiguity has forced branching.
///
/// `Clone` is a full deep copy of every branch — fine for evaluation tools
/// comparing two consecutive nights, never on the tracking path (see
/// [`Self::advance_one_night`]).
#[derive(Clone, Default)]
pub struct BranchCollection {
    pub branches: Vec<Branch>,
    /// Exposed for observability, not just diagnostics: observations
    /// consumed by a candidate extension of an existing lineage during the
    /// night just advanced, where that candidate branch was itself pruned
    /// before surviving to `branches` — see
    /// [`NightSession::close`]. These were already given back to that same
    /// night's discovery
    /// step this same night (see that method's doc), so a caller does not
    /// need to do anything with this field to benefit from that — it's
    /// informational only at this point (e.g. for reporting/telemetry).
    /// Empty before the first `advance_one_night` call and on nights where
    /// `self` started empty (nothing to advance/prune).
    pub last_night_consumed_then_pruned_ids: HashSet<ObsId>,
    /// Per-lineage gate records from the night just advanced — passive
    /// diagnostics for gate-selectivity analysis (see
    /// [`GateRecord`]). Not persisted in the
    /// snapshot (ephemeral, one night's worth); empty before the first
    /// `advance_one_night` and on nights that started empty.
    pub last_night_gate_records: Vec<GateRecord>,
    /// Night index this collection was last advanced to — the `current_step`
    /// a caller should pass into the next [`Self::advance_one_night`] call.
    /// `0` for a fresh/empty collection.
    pub current_step: usize,
    /// Next free branch / lineage ids, persisted so that no id is ever
    /// handed out twice across nights or process restarts (see
    /// [`IdCounters`]).
    pub ids: IdCounters,
    /// The run these ids belong to (see [`RunId`]); `None` for a
    /// collection built by hand or read from a snapshot older than format
    /// `2`. Carried unchanged through every night.
    pub run_id: Option<RunId>,
    /// Last night advanced with a known [`NightId`]; `None` for a fresh
    /// collection, or when no night was ever named. A
    /// night at or before it is refused by [`NightSession::begin`] (see
    /// [`Self::is_night_closed`]).
    pub last_closed_night_id: Option<NightId>,
    /// Reconstructions of the lineages that stopped being propagated
    /// **during the night just advanced** — see [`ArchivedTrajectory`] and
    /// [`purge_one_lineage`](super::pruning::purge_one_lineage).
    ///
    /// **Not cumulative** during live tracking: [`Self::advance_one_night`]
    /// returns only this night's fresh batch here (like `last_night_*`), not
    /// the run's full archive — the caller (`fink-fat track`'s loop) is
    /// expected to append it to the on-disk log
    /// (`fink_fat_io::archive::Appender`) and drop it before the next call,
    /// rather than let it accumulate in RAM for the whole run (that
    /// accumulation, plus a full clone of it every night, is exactly what
    /// this field's contract used to cost before archived trajectories
    /// moved to a dedicated append-only log — see
    /// [`super::ARCHIVE_LOG_FILENAME`]).
    ///
    /// Offline consumers (`fink-fat convert`, `tracking_analysis`) that need
    /// the *full* run's archive should instead load it explicitly with
    /// `fink_fat_io::archive::read_log` and assign it to this field themselves
    /// after loading a snapshot — at that point it *is* the cumulative
    /// history, since nothing else populates it. This dual meaning
    /// (per-night delta during tracking vs. explicit cumulative load
    /// offline) is a deliberate trade-off to avoid a signature change
    /// rippling through every offline consumer of `.archived`.
    pub archived: Vec<ArchivedTrajectory>,
    /// Protected lineages out of the live set, waiting for an admin to
    /// delete or reactivate them (see [`lifecycle`](super::lifecycle)).
    /// Persisted, never propagated; their branches stay in the database's
    /// trajectory tables ([`Self::published_branches`]).
    pub trashed: Vec<TrashedLineage>,
    /// Admin commands applied by the engine whose outcome the database may
    /// not have recorded yet (see
    /// [`lifecycle`](super::lifecycle#exactly-once)). Persisted; a caller
    /// clears it once a sync recorded them. Recording them again is
    /// harmless.
    pub pending_command_outcomes: Vec<AppliedCommand>,
    /// What happened during the night just advanced (see
    /// [`night_report`](super::night_report)), its alert counts at zero;
    /// `None` before the first night and after a snapshot load. Not
    /// persisted: a caller that publishes it moves it to
    /// [`Self::pending_night_reports`] before saving the snapshot.
    pub last_night_report: Option<NightReport>,
    /// Night reports the database may not have written yet (see
    /// [`night_report`](super::night_report#exactly-once)). Persisted; a
    /// caller clears it once a sync wrote them. Writing them again is
    /// harmless.
    pub pending_night_reports: Vec<NightReport>,
    /// The seeding's window of recent tracklets and their links (see
    /// [`SeedingState`]). Persisted.
    pub seeding: SeedingState,
}

/// Structured log events for the per-night `BranchCollection` pipeline
/// entry point. See [`crate::logging`] for the `.emit()` pattern.
pub enum CollectionEvent {
    Start,
    InputSummary {
        n_observations: usize,
        current_step: usize,
    },
    SkipPropagation,
    Advancing,
    SeedingNewLineages,
    End {
        n_branches: usize,
    },
}

crate::impl_log_target!(
    CollectionEvent,
    "collection",
    "Per-night BranchCollection pipeline entry point (advance_one_night)",
    [tracing::Level::INFO, tracing::Level::DEBUG]
);

impl CollectionEvent {
    pub fn emit(&self) {
        use CollectionEvent::*;
        match self {
            Start => {
                tracing::info!(target: CollectionEvent::TARGET, "Start of the advance one night pipeline")
            }
            InputSummary {
                n_observations,
                current_step,
            } => tracing::debug!(
                target: CollectionEvent::TARGET, n_observations, current_step, "Advance one night: input summary"
            ),
            SkipPropagation => tracing::info!(
                target: CollectionEvent::TARGET, "Branches is empty, skip the kalman propagation"
            ),
            Advancing => tracing::info!(
                target: CollectionEvent::TARGET, "Find previous branches, perform kalman one night advance"
            ),
            SeedingNewLineages => {
                tracing::info!(target: CollectionEvent::TARGET, "Start new seeds generation")
            }
            End { n_branches } => tracing::info!(
                target: CollectionEvent::TARGET, n_branches, "End of the advance one night pipeline"
            ),
        }
    }

    pub fn span() -> tracing::Span {
        tracing::info_span!(target: CollectionEvent::TARGET, "Advance one night")
    }
}

impl BranchCollection {
    /// Whether `night_id` was already advanced into this collection — it is
    /// at or before [`Self::last_closed_night_id`]. A resumed run skips such
    /// nights; [`NightSession::begin`] refuses them.
    pub fn is_night_closed(&self, night_id: NightId) -> bool {
        self.last_closed_night_id
            .is_some_and(|last_closed| night_id <= last_closed)
    }

    pub fn empty() -> Self {
        BranchCollection {
            branches: Vec::new(),
            last_night_consumed_then_pruned_ids: HashSet::new(),
            last_night_gate_records: Vec::new(),
            current_step: 0,
            ids: IdCounters::default(),
            run_id: None,
            last_closed_night_id: None,
            archived: Vec::new(),
            trashed: Vec::new(),
            pending_command_outcomes: Vec::new(),
            last_night_report: None,
            pending_night_reports: Vec::new(),
            seeding: SeedingState::default(),
        }
    }

    /// Every branch the database's trajectory tables hold for this
    /// collection: the live branches, then the trashed lineages' (see
    /// [`Self::trashed`]).
    pub fn published_branches(&self) -> impl Iterator<Item = &Branch> {
        self.branches
            .iter()
            .chain(self.trashed.iter().map(|trashed| &trashed.branch))
    }

    pub fn len(&self) -> usize {
        self.branches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }

    /// Advance the collection by one night — the batch driver of a
    /// [`NightSession`].
    ///
    /// Groups `night_obs` into visits
    /// ([`group_observations_into_visits`]), feeds them in chronological
    /// order to [`NightSession::advance_visit`], then closes the night
    /// ([`NightSession::close`]: N-scan pruning, stale purge, discovery of new
    /// lineages from the unclaimed observations). When `self` is empty (night
    /// 0, or no lineage survived) the visit loop is skipped entirely and every
    /// observation goes to discovery. A caller never special-cases "first
    /// night" vs. "later night".
    ///
    /// Consumes `self`, so the night is advanced without ever copying the
    /// branch set (see [`NightSession::begin`]). A caller that still needs
    /// the previous night's state must `clone()` it first.
    ///
    /// # Arguments
    /// * `night_obs` – This night's observations.
    /// * `obs_dataset`, `kalman_context` – Shared ephemeris/observation
    ///   context, threaded through to both phases.
    /// * `seeding_context` – The seeding's read-only context, for the
    ///   discovery of new lineages.
    /// * `engine_config` – Supplies the branching/pruning parameters
    ///   (`advance_params`), the lineage-filter settings and the HEALPix depth.
    /// * `current_step` – Current night index, for N-scan bookkeeping.
    /// * `night_id` – The night being advanced, when known (see
    ///   [`NightSession::begin`]).
    ///
    /// # Returns
    /// The next `BranchCollection`.
    ///
    /// # Errors
    /// [`EngineError::NightAlreadyClosed`] when `night_id` was already
    /// advanced, or the seeding's error (see [`NightSession::close`]).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_one_night(
        self,
        night_obs: &[&Observation],
        obs_dataset: &ObsDataset,
        engine_config: &EngineConfig,
        kalman_context: &KalmanContext,
        seeding_context: &SeedingContext,
        current_step: usize,
        night_id: Option<NightId>,
    ) -> Result<Self, EngineError> {
        let _enter = CollectionEvent::span().entered();

        CollectionEvent::Start.emit();
        CollectionEvent::InputSummary {
            n_observations: night_obs.len(),
            current_step,
        }
        .emit();

        let spatial_binner = HealpixBinner::new(engine_config.healpix_depth);
        let params = &engine_config.advance_params;
        let ephemeris = SiteEphemeris::new(obs_dataset, kalman_context);
        let settings = VisitSettings::new(kalman_context, engine_config);
        let starts_empty = self.branches.is_empty();
        let mut session = NightSession::begin(self, night_id, current_step)?;

        if starts_empty {
            CollectionEvent::SkipPropagation.emit();
        } else {
            CollectionEvent::Advancing.emit();
            let _advance = OrchestrateEvent::span().entered();
            let visits =
                group_observations_into_visits(night_obs, params.visit_epoch_tolerance_days);
            let n_visits = visits.len();
            OrchestrateEvent::VisitSummary { n_visits }.emit();
            let visit_progress_modulo = (n_visits / 100).max(1);
            for (visit_index, visit) in visits.iter().enumerate() {
                if visit_index % visit_progress_modulo == 0 {
                    OrchestrateEvent::VisitProgress {
                        visit_index,
                        n_visits,
                    }
                    .emit();
                }
                session.advance_visit(visit, &ephemeris, settings, &spatial_binner);
            }
        }

        CollectionEvent::SeedingNewLineages.emit();
        let next = session.close(night_obs, kalman_context, seeding_context, engine_config)?;

        CollectionEvent::End {
            n_branches: next.branches.len(),
        }
        .emit();
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_night_closed_compares_with_the_last_closed_night() {
        let mut collection = BranchCollection::empty();
        assert!(!collection.is_night_closed(NightId(0)));
        collection.last_closed_night_id = Some(NightId(10));
        assert!(collection.is_night_closed(NightId(9)));
        assert!(collection.is_night_closed(NightId(10)));
        assert!(!collection.is_night_closed(NightId(11)));
    }
}
