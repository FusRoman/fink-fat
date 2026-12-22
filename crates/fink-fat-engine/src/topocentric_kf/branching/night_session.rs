//! Incremental, visit-by-visit advance of a [`BranchCollection`] through one
//! night: [`NightSession::begin`] → [`NightSession::advance_visit`] (once per
//! visit, in chronological order) → [`NightSession::close`].
//!
//! # Why a session and not one call per night
//!
//! Association is inherently **per visit** (one exposure epoch): clutter
//! density, top-K candidate selection and the single null branch per lineage
//! all need the visit's complete set of alerts (see the
//! [`orchestrate`](super::orchestrate) module doc). Pruning (N-scan, stale
//! purge) and discovery of new lineages are inherently **per night**. A
//! batch run has the whole night up front and could do both in one call, but
//! a streaming consumer receives visits one at a time over ~8 hours; the
//! session holds the night's in-flight state between those visits so both
//! callers drive exactly the same code.
//!
//! [`BranchCollection::advance_one_night`] is the batch wrapper: it groups the
//! night into visits ([`group_observations_into_visits`](super::visit::group_observations_into_visits))
//! and feeds them through a session.
//!
//! # Borrowing contract
//!
//! The session never retains a borrow of the [`ObsDataset`] or of any
//! [`Observation`] across calls: every method takes them as arguments. A
//! streaming caller is therefore free to grow its dataset (e.g. with
//! `ObsDataset::push_observation`) between two visits.
//!
//! # Only the lineages near a visit are looked at
//!
//! The live branches are held per lineage ([`LineageSlots`]), and a
//! [`NightLineageIndex`] tells which of them may be near a visit's alerts
//! (see [`prefilter`](super::prefilter)): a visit runs the pre-filter only
//! on those, rewrites the slots of the lineages that branched and leaves
//! every other branch in place. The first resolved visit of the night is the one
//! exception: it also sorts and caps every lineage once, exactly what a
//! top-B pass over the whole live set did at every visit before, so the
//! branches kept, their order and the gate records are unchanged by this
//! layout. (Only a hand-assembled collection whose lineages are not stored
//! contiguously would see its first visit's gate records in a different
//! order.)

use std::collections::HashSet;
use std::sync::atomic::AtomicU64;

use nalgebra::Vector3;

use photom::{
    NightId,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};
use rayon::prelude::*;

use crate::{
    engine_config::{
        kalman_context::KalmanContext, main_config::EngineConfig,
        night_advance_params::NightAdvanceParams,
    },
    error::EngineError,
    seeding::{SeedingContext, SeedingState},
    sky_index::{bucket::build_alert_bucket_index, healpix_binner::HealpixBinner},
    topocentric_kf::branching::{
        ArchivedTrajectory, Branch, BranchCollection,
        discovery::seed_new_lineages,
        lifecycle::{
            AdminCommand, AppliedCommand, CommandOutcome, LifecycleMark, TrashedLineage,
            resolve_admin_commands,
        },
        lineage_slots::{LineageSlot, LineageSlots},
        night_report::{AlertCounts, NightReport, lineage_night_updates},
        orchestrate::{
            GateRecord, OrchestrateEvent, lineage_might_be_in_visit, prefilter_path,
            resolve_observer_state, spawn_branches_for_lineage,
        },
        prefilter::{
            Coverage, NightLineageIndex, PrefilterPath, Window, index::slot_id, path_coverage,
        },
        pruning::{
            LineageFate, PrunableBranch, PruningEvent, StalePurge, archive_entry, cap_one_lineage,
            n_scan_one_lineage, purge_one_lineage, stale_purge_enabled,
        },
        run_id::RunId,
        visit::Visit,
    },
};

/// Next free `branch_id` / `lineage_id` — the only source of new ids during a
/// night, shared by the visit-level branching step and the end-of-night
/// discovery step so neither can hand out an id the other already used.
///
/// Two separate counters on purpose: `branch_id`s grow at every branching
/// event, `lineage_id`s only when discovery seeds a new lineage (see
/// [`seed_new_lineages`]).
///
/// Persisted with the collection (see
/// [`BranchCollection::ids`]), so both counters are monotone across nights
/// and process restarts: an id is never handed out twice, even once its last
/// holder has been pruned or archived.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct IdCounters {
    /// Next `branch_id` to hand out.
    pub next_branch_id: u64,
    /// Next `lineage_id` to hand out.
    pub next_lineage_id: u64,
}

impl IdCounters {
    /// Counters strictly above every `(branch_id, lineage_id)` pair of `ids`
    /// (`0` when empty).
    ///
    /// Only a lower bound on the true counters: an id whose last holder was
    /// pruned or archived is not in `ids` and could be re-issued. Used to
    /// guard against hand-assembled collections.
    pub fn above(ids: impl IntoIterator<Item = (u64, u64)>) -> Self {
        ids.into_iter()
            .fold(Self::default(), |acc, (branch_id, lineage_id)| Self {
                next_branch_id: acc.next_branch_id.max(branch_id + 1),
                next_lineage_id: acc.next_lineage_id.max(lineage_id + 1),
            })
    }

    /// [`Self::above`] over the ids of live `branches`.
    pub fn above_live_branches(branches: &[Branch<'_, '_>]) -> Self {
        Self::above(branches.iter().map(|b| (b.branch_id, b.lineage_id)))
    }

    /// Component-wise maximum: counters safe with respect to both `self` and
    /// `other`.
    pub fn max(self, other: Self) -> Self {
        Self {
            next_branch_id: self.next_branch_id.max(other.next_branch_id),
            next_lineage_id: self.next_lineage_id.max(other.next_lineage_id),
        }
    }
}

/// What one [`NightSession::advance_visit`] call did — cheap counters for a
/// caller's observability (the session itself only logs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisitOutcome {
    /// `false` when the visit's observer state could not be resolved: the
    /// visit was skipped and every lineage carried over unchanged.
    pub observer_resolved: bool,
    /// Lineages that ran the full propagation + gate this visit (passed the
    /// coarse pre-filter and propagated successfully).
    pub n_lineages_gated: usize,
    /// Lineages the pre-filter test was run on: those the
    /// [`NightLineageIndex`] found near the visit's alerts.
    pub n_lineages_tested: usize,
    /// Live branches after this visit's top-B cap.
    pub n_branches: usize,
}

/// [`NightSession::begin`] refused to open a night: the error, plus the
/// collection it was given, handed back untouched so a long-lived caller
/// (e.g. a stream consumer) keeps its state.
///
/// Converts into [`EngineError`] (dropping the collection) for callers that
/// just propagate with `?`.
pub struct NightRefused<'state_lf, 'filter_config> {
    /// Why the night was refused.
    pub error: EngineError,
    /// The collection passed to [`NightSession::begin`], unchanged (boxed
    /// to keep the `Result` small on the success path).
    pub collection: Box<BranchCollection<'state_lf, 'filter_config>>,
}

impl std::fmt::Debug for NightRefused<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NightRefused")
            .field("error", &self.error)
            .field("n_branches", &self.collection.branches.len())
            .finish()
    }
}

impl From<NightRefused<'_, '_>> for EngineError {
    fn from(refused: NightRefused<'_, '_>) -> Self {
        refused.error
    }
}

/// In-flight state of one night being advanced visit by visit — see the
/// [module doc](self).
pub struct NightSession<'state_lf, 'filter_config> {
    /// Night index being advanced (N-scan / staleness bookkeeping).
    current_step: usize,
    /// The night being advanced, when the caller named it (recorded on
    /// lifecycle events, see [`LifecycleMark`]).
    night_id: Option<NightId>,
    /// What [`BranchCollection::last_closed_night_id`] becomes at
    /// [`Self::close`]: the night being advanced, or the previous value when
    /// the caller did not name the night.
    last_closed_night_id: Option<NightId>,
    /// Live branches, by lineage; a visit rewrites only the slots it
    /// touches.
    slots: LineageSlots<LiveBranch<'state_lf, 'filter_config>>,
    /// Epoch of tonight's first resolved visit, `None` before it: the
    /// pre-filter's windows are laid end to end from there, and every
    /// lineage has been capped once (see [`Self::advance_visit`]).
    window_origin: Option<f64>,
    /// Which lineages may be near a visit, over the current window; built at
    /// the first resolved visit.
    index: Option<NightLineageIndex>,
    /// Observer state at both ends of the current window, to predict the
    /// knots of the branches spawned during it.
    window_observers: WindowObservers,
    /// The current visit's candidate slots (reused buffer).
    candidate_slots: Vec<u32>,
    /// Index builds tonight.
    n_index_builds: usize,
    /// Over tonight's resolved visits: lineages the pre-filter was run on,
    /// and lineages live.
    n_lineages_tested: usize,
    n_lineage_visits: usize,
    /// Every observation that passed some lineage's gate tonight.
    consumed_observation_ids: HashSet<ObsId>,
    /// Gate diagnostics, one per (lineage, visit) that gated a candidate.
    gate_records: Vec<GateRecord>,
    /// Id source for branches spawned tonight and lineages seeded at close.
    ids: IdCounters,
    /// The run of `ids`, handed over unchanged to the closed collection.
    run_id: Option<RunId>,
    /// The trash, taken from the collection: admin commands take lineages
    /// out of it, the stale purge at close adds to it.
    trashed: Vec<TrashedLineage<'state_lf, 'filter_config>>,
    /// Applied admin commands not yet recorded by the database: those of
    /// the collection, then tonight's.
    pending_command_outcomes: Vec<AppliedCommand>,
    /// Trajectories archived tonight by admin commands; the stale purge's
    /// are added at close.
    archived: Vec<ArchivedTrajectory>,
    /// Night reports a sync has not written yet, carried over unchanged
    /// (see [`night_report`](super::night_report#exactly-once)).
    pending_night_reports: Vec<NightReport>,
    /// The seeding's state, carried over to the closed collection.
    seeding: SeedingState,
    /// The lineage-id counter when the night opened: lineages at or above
    /// it are tonight's seeds (see [`lineage_night_updates`]).
    first_new_lineage_id: u64,
    /// Lineages reactivated by admin commands tonight.
    n_reactivated: usize,
    /// Visits fed to [`Self::advance_visit`] so far.
    n_visits: usize,
    /// Of those, visits skipped because the observer state did not resolve.
    n_unresolved_visits: usize,
}

impl<'state_lf, 'filter_config> NightSession<'state_lf, 'filter_config> {
    /// Open a night on top of `collection`.
    ///
    /// # Arguments
    /// * `collection` – State left by the previous night, consumed: its
    ///   branches become the session's live set without being copied (at
    ///   LSST scale a clone of every branch is the night's largest
    ///   allocation). Its per-night outputs (`archived`, `last_night_*`) are
    ///   dropped — flush them before. Its trash and its pending command
    ///   outcomes are carried over. A caller that still needs the previous
    ///   state afterwards clones it explicitly.
    /// * `night_id` – Night being advanced, when the caller knows it. Recorded
    ///   as the collection's last closed night at [`Self::close`], which lets
    ///   a resumed run skip nights it already processed. `None` (e.g. an
    ///   input without a night index) disables that check for this night.
    /// * `current_step` – Night index being advanced.
    ///
    /// # Errors
    /// [`NightRefused`] carrying [`EngineError::NightAlreadyClosed`] (and the
    /// untouched `collection`) when `night_id` is not after `collection`'s
    /// last closed night (see [`BranchCollection::is_night_closed`]).
    pub fn begin(
        collection: BranchCollection<'state_lf, 'filter_config>,
        night_id: Option<NightId>,
        current_step: usize,
    ) -> Result<Self, NightRefused<'state_lf, 'filter_config>> {
        if let Some(night_id) = night_id
            && let Some(last_closed) = collection.last_closed_night_id
            && night_id <= last_closed
        {
            return Err(NightRefused {
                error: EngineError::NightAlreadyClosed {
                    night_id,
                    last_closed,
                },
                collection: Box::new(collection),
            });
        }
        // The persisted counters are authoritative; the scan only guards a
        // collection assembled by hand through its public fields.
        let ids = collection
            .ids
            .max(IdCounters::above_live_branches(&collection.branches));
        Ok(Self {
            current_step,
            night_id,
            last_closed_night_id: night_id.or(collection.last_closed_night_id),
            slots: LineageSlots::from_members(
                collection.branches.into_iter().map(LiveBranch::new),
                |live| live.branch.lineage_id,
            ),
            window_origin: None,
            index: None,
            window_observers: WindowObservers::default(),
            candidate_slots: Vec::new(),
            n_index_builds: 0,
            n_lineages_tested: 0,
            n_lineage_visits: 0,
            consumed_observation_ids: HashSet::new(),
            gate_records: Vec::new(),
            ids,
            run_id: collection.run_id,
            trashed: collection.trashed,
            pending_command_outcomes: collection.pending_command_outcomes,
            archived: Vec::new(),
            pending_night_reports: collection.pending_night_reports,
            seeding: collection.seeding,
            first_new_lineage_id: ids.next_lineage_id,
            n_reactivated: 0,
            n_visits: 0,
            n_unresolved_visits: 0,
        })
    }

    /// Night index being advanced.
    pub fn current_step(&self) -> usize {
        self.current_step
    }

    /// Number of live branches right now (after the last visit's cap).
    pub fn n_branches(&self) -> usize {
        self.slots.n_members()
    }

    /// Number of live lineages right now.
    pub fn n_lineages(&self) -> usize {
        self.slots.len()
    }

    /// Visits fed to [`Self::advance_visit`] so far.
    pub fn n_visits(&self) -> usize {
        self.n_visits
    }

    /// Visits skipped because their observer state could not be resolved.
    pub fn n_unresolved_visits(&self) -> usize {
        self.n_unresolved_visits
    }

    /// Lineages in the trash right now.
    pub fn trashed(&self) -> &[TrashedLineage<'state_lf, 'filter_config>] {
        &self.trashed
    }

    /// Apply admin commands to the trash (see
    /// [`lifecycle`](super::lifecycle)), in order:
    ///
    /// * [`AdminAction::Delete`](super::lifecycle::AdminAction::Delete): the
    ///   lineage leaves the trash and is archived with tonight's archived
    ///   trajectories (dropped without an archive when its arc is too thin,
    ///   see `archive_entry`);
    /// * [`AdminAction::Reactivate`](super::lifecycle::AdminAction::Reactivate):
    ///   the lineage goes back to the live branches, marked reactivated
    ///   tonight — its staleness age restarts from zero;
    /// * a designation absent from the trash gives
    ///   [`CommandOutcome::NotInTrash`], and nothing changes.
    ///
    /// A command already applied (its id among the pending outcomes) is
    /// skipped, so a command read again before the database recorded its
    /// outcome is never applied twice.
    ///
    /// To call before the first [`Self::advance_visit`], so a reactivated
    /// lineage takes part in the whole night (later, it misses the visits
    /// already advanced).
    ///
    /// # Arguments
    /// * `commands` – Commands in the order they were queued.
    ///
    /// # Returns
    /// The commands applied now, with their outcomes; they are also added
    /// to the pending outcomes the closed collection carries.
    pub fn apply_admin_commands(&mut self, commands: &[AdminCommand]) -> Vec<AppliedCommand> {
        let now = LifecycleMark::new(self.current_step, self.night_id);
        let already_applied = self
            .pending_command_outcomes
            .iter()
            .map(|applied| applied.command_id)
            .collect();
        let resolved = resolve_admin_commands(
            commands,
            self.trashed
                .iter()
                .map(|trashed| trashed.lineage_designation().clone()),
            &already_applied,
        );

        let mut applied = Vec::with_capacity(resolved.len());
        for (command, outcome) in resolved {
            let taken = take_from_trash(&mut self.trashed, |trashed| {
                outcome != CommandOutcome::NotInTrash
                    && *trashed.lineage_designation() == command.lineage_designation
            });
            for trashed in taken {
                let mut branch = trashed.branch;
                match outcome {
                    CommandOutcome::Deleted => {
                        self.archived
                            .extend(archive_entry(&branch, 0, self.current_step))
                    }
                    CommandOutcome::Reactivated => {
                        branch.reactivated_at = Some(now);
                        self.slots
                            .push(branch.lineage_id, vec![LiveBranch::new(branch)]);
                        self.n_reactivated += 1;
                    }
                    CommandOutcome::NotInTrash => {}
                }
            }
            applied.push(AppliedCommand {
                command_id: command.id,
                outcome,
                applied_at: now,
            });
        }
        self.pending_command_outcomes.extend_from_slice(&applied);
        applied
    }

    /// Fold one visit into the night: propagate every lineage that may be in
    /// the visit's footprint, gate its candidates, branch (one branch per
    /// candidate plus the null branch), then cap to the top-B branches per
    /// lineage.
    ///
    /// Visits must be fed in chronological order; each must be complete (all
    /// of its alerts), since clutter density and the null branch are
    /// per-visit quantities.
    ///
    /// # Arguments
    /// * `visit` – One exposure's observations (see [`Visit`]).
    /// * `obs_dataset`, `kalman_context` – Resolve the visit's observer
    ///   heliocentric state at its epoch.
    /// * `params` – Branching / gating tuning.
    /// * `spatial_binner` – HEALPix binner for the visit's alert index.
    pub fn advance_visit(
        &mut self,
        visit: &Visit<'_>,
        obs_dataset: &ObsDataset,
        kalman_context: &KalmanContext,
        params: &NightAdvanceParams,
        spatial_binner: &HealpixBinner,
    ) -> VisitOutcome {
        self.n_visits += 1;
        if self.slots.is_empty() {
            return VisitOutcome {
                observer_resolved: true,
                ..VisitOutcome::default()
            };
        }

        let Ok((r_obs, v_obs)) = resolve_observer_state(
            obs_dataset,
            kalman_context,
            visit.representative_obs,
            visit.epoch,
        ) else {
            OrchestrateEvent::ObserverResolutionFailed { epoch: visit.epoch }.emit();
            self.n_unresolved_visits += 1;
            return VisitOutcome {
                observer_resolved: false,
                n_branches: self.slots.n_members(),
                ..VisitOutcome::default()
            };
        };

        // The pre-filter's windows are laid end to end from the first visit
        // whose observer state resolves. Until that visit, every earlier one
        // was skipped without touching the slots.
        let first_resolved_visit = self.window_origin.is_none();
        let window_origin = *self.window_origin.get_or_insert(visit.epoch);

        // Built once per VISIT, reused by every lineage's cheap pre-filter,
        // candidate search and clutter-density lookup this visit.
        let visit_bucket_index =
            build_alert_bucket_index(visit.observations.iter().copied(), spatial_binner);

        // Only the lineages registered under a cell holding one of the
        // visit's alerts can pass the pre-filter (see `prefilter`).
        let observer = PrefilterObserver {
            obs_dataset,
            kalman_context,
            representative_obs: visit.representative_obs,
        };
        self.refresh_index(
            visit.epoch,
            window_origin,
            &observer,
            params,
            spatial_binner,
        );
        let index = self.index.as_ref().expect("refresh_index builds the index");
        index.candidates(
            visit_bucket_index.buckets.keys().copied(),
            &mut self.candidate_slots,
        );
        self.n_lineages_tested += self.candidate_slots.len();
        self.n_lineage_visits += self.slots.len();

        // Per-branch work is independent within a visit (each branch only
        // ever reads its own filter) and dominated by the two-body Kepler
        // propagation in `spawn_branches_for_lineage` — parallelize across
        // lineages via rayon. The slots are only read here, and only the
        // candidates': a lineage none of whose branches passed the pre-filter
        // returns nothing and is never touched again this visit.
        // `next_branch_id` is a shared atomic counter (branch ids are opaque
        // unique keys, never relied on for ordering — see `branch_id.rs`).
        let next_branch_id = AtomicU64::new(self.ids.next_branch_id);
        let current_step = self.current_step;
        let advance_member = |member: &LiveBranch<'state_lf, 'filter_config>| {
            let lineage = &member.branch;
            let path = member
                .path
                .as_ref()
                .expect("every indexed branch has a path");
            if !lineage_might_be_in_visit(path, visit, &visit_bucket_index, params, spatial_binner)
            {
                // No alert anywhere near this lineage's path or its search
                // region — skip the Kepler solve entirely. The branch carries
                // over unchanged, picked up again whenever a later visit's
                // alerts land nearby.
                return None;
            }
            // `None` when the filter failed to propagate this visit (rare,
            // but not impossible — see
            // `outfit_propagate_universal_failures.md`): treated like "no
            // candidate nearby", the branch carries over unchanged rather
            // than losing its whole track history.
            let (spawned, consumed) = spawn_branches_for_lineage(
                lineage,
                &visit_bucket_index,
                visit.epoch,
                r_obs,
                v_obs,
                params,
                spatial_binner,
                &next_branch_id,
                current_step,
            )?;
            Some(BranchAdvance {
                spawned,
                record: GateRecord {
                    lineage_id: lineage.lineage_id,
                    nights_since_seed: current_step.saturating_sub(lineage.last_real_update_step),
                    gated_obs_ids: consumed,
                },
            })
        };
        let slots = self.slots.slots();
        let advanced: Vec<(usize, Vec<Option<BranchAdvance<'state_lf, 'filter_config>>>)> = self
            .candidate_slots
            .par_iter()
            .filter_map(|&slot| {
                let index = slot as usize;
                map_if_any(slots[index].members(), advance_member).map(|steps| (index, steps))
            })
            .collect();
        self.ids.next_branch_id = next_branch_id.into_inner();

        // Sequential write-back, slot order then branch order: the gate
        // records come out in the order of the live branches. Top-B pruning
        // after every visit — branch counts multiply at every branching
        // event; left unbounded across a night's worth of visits this would
        // explode long before the night ends.
        let mut n_lineages_gated = 0;
        let mut n_before_cap = self.slots.n_members();
        let rewritten: Vec<usize> = advanced.iter().map(|(index, _)| *index).collect();
        for (index, steps) in advanced {
            self.slots.rewrite(index, |members| {
                let mut next = Vec::with_capacity(members.len() + 1);
                n_before_cap -= members.len();
                for (member, step) in members.into_iter().zip(steps) {
                    let Some(BranchAdvance { spawned, record }) = step else {
                        next.push(member);
                        continue;
                    };
                    n_lineages_gated += 1;
                    self.consumed_observation_ids
                        .extend(record.gated_obs_ids.iter().copied());
                    self.gate_records.push(record);
                    next.extend(spawned.into_iter().map(LiveBranch::new));
                }
                n_before_cap += next.len();
                cap_one_lineage(&mut next, params.branch_cap);
                next
            });
        }
        // The lineages that branched have new branches, whose filter sits at
        // this visit: give them a path and register the lineages again, for
        // the rest of the window.
        self.index_lineages(&rewritten, params, spatial_binner);
        if first_resolved_visit {
            // The incoming lineages have not been capped by any visit yet.
            // Dropping branches can only shrink a lineage's coverage, so the
            // index stays a superset without registering them again.
            self.slots
                .par_rewrite_all(|members| cap_one_lineage(members, params.branch_cap));
        }
        PruningEvent::TopBSummary {
            n_before: n_before_cap,
            n_after: self.slots.n_members(),
            n_lineages: self.slots.len(),
        }
        .emit();

        VisitOutcome {
            observer_resolved: true,
            n_lineages_gated,
            n_lineages_tested: self.candidate_slots.len(),
            n_branches: self.slots.n_members(),
        }
    }

    /// Make sure the lineage index covers `epoch` and every live lineage.
    ///
    /// When there is no index yet or `epoch` falls outside its window, open
    /// the window of the grid laid from `window_origin` that holds `epoch`:
    /// predict every branch's path over it (one prediction per branch, the
    /// start knot being carried over from the previous window when they
    /// touch) and build the index. Otherwise, index the lineages added since
    /// (reactivated by an admin command).
    fn refresh_index(
        &mut self,
        epoch: f64,
        window_origin: f64,
        observer: &PrefilterObserver<'_, '_>,
        params: &NightAdvanceParams,
        binner: &HealpixBinner,
    ) {
        if let Some(index) = &self.index
            && index.window().contains(epoch)
        {
            let added: Vec<usize> = (index.n_slots()..self.slots.len()).collect();
            self.index_lineages(&added, params, binner);
            return;
        }

        let window = Window::on_grid(window_origin, params.prefilter_window_days, epoch);
        let observers = WindowObservers {
            at_start: observer.at(window.start),
            at_end: observer.at(window.end),
        };
        self.slots.par_rewrite_all(|members| {
            for member in members {
                let carried = member.path.as_ref().and_then(PrefilterPath::end_knot);
                member.path = Some(prefilter_path(
                    &member.branch,
                    window,
                    carried,
                    observers.at_start,
                    observers.at_end,
                    params,
                ));
            }
        });
        let every_slot: Vec<usize> = (0..self.slots.len()).collect();
        let coverages = slot_coverages(&self.slots, &every_slot, window, params, binner);
        let index = NightLineageIndex::build(window, coverages);
        OrchestrateEvent::PrefilterIndexBuilt {
            window_start: window.start,
            n_lineages: index.n_slots(),
            n_wide: index.n_wide(),
        }
        .emit();
        self.n_index_builds += 1;
        self.index = Some(index);
        self.window_observers = observers;
    }

    /// Give a path over the current window to every branch of the slots
    /// `which` that has none yet, then register those slots in the index
    /// again (or for the first time).
    fn index_lineages(
        &mut self,
        which: &[usize],
        params: &NightAdvanceParams,
        binner: &HealpixBinner,
    ) {
        let Some(index) = &mut self.index else {
            return;
        };
        let window = index.window();
        let observers = self.window_observers;
        let slots = self.slots.slots();
        let new_paths: Vec<Vec<Option<PrefilterPath>>> = which
            .par_iter()
            .map(|&slot| {
                slots[slot]
                    .members()
                    .iter()
                    .map(|member| {
                        member.path.is_none().then(|| {
                            prefilter_path(
                                &member.branch,
                                window,
                                None,
                                observers.at_start,
                                observers.at_end,
                                params,
                            )
                        })
                    })
                    .collect()
            })
            .collect();
        for (&slot, paths) in which.iter().zip(new_paths) {
            self.slots.rewrite(slot, |mut members| {
                for (member, path) in members.iter_mut().zip(paths) {
                    if path.is_some() {
                        member.path = path;
                    }
                }
                members
            });
        }
        let coverages = slot_coverages(&self.slots, which, window, params, binner);
        for (slot, coverage) in which.iter().zip(&coverages) {
            index.register(slot_id(*slot), coverage);
        }
    }

    /// Close the night: N-scan pruning and stale-lineage purge, then seed new
    /// lineages from the observations no surviving branch claimed.
    ///
    /// # Arguments
    /// * `night_obs` – Every observation of the night, in any order (the
    ///   seeding sorts them). Observations that reached no
    ///   [`Self::advance_visit`] call (e.g. a streaming consumer's late
    ///   alerts) belong here too: they simply land in the leftover pool.
    /// * `kalman_context`, `engine_config` – Same context as the visits;
    ///   `engine_config` supplies the pruning parameters and the new
    ///   lineages' filter settings.
    /// * `seeding_context` – The seeding's read-only context. New lineages
    ///   are seeded only for a night with an identifier (see
    ///   [`seed_new_lineages`]).
    ///
    /// # Returns
    /// The collection for the next night (`current_step + 1`), carrying this
    /// night's archived arcs (stale purge and admin deletes), gate records,
    /// consumed-then-pruned ids and [`NightReport`] (alert counts left at
    /// zero), the trash (with the protected lineages gone stale tonight), the
    /// pending command outcomes and night reports, the advanced id counters
    /// and the night as its last closed one.
    ///
    /// # Errors
    /// Propagates a discovery failure (see [`seed_new_lineages`]).
    pub fn close(
        mut self,
        night_obs: &[&Observation],
        kalman_context: &'state_lf KalmanContext,
        seeding_context: &SeedingContext,
        engine_config: &'filter_config EngineConfig,
    ) -> Result<BranchCollection<'state_lf, 'filter_config>, EngineError> {
        let params = &engine_config.advance_params;
        OrchestrateEvent::PrefilterNightSummary {
            n_visits: self.n_visits,
            n_index_builds: self.n_index_builds,
            n_lineages_tested: self.n_lineages_tested,
            n_lineage_visits: self.n_lineage_visits,
        }
        .emit();

        // N-scan and the stale purge stay at night granularity: once, after
        // every visit this night has been folded in. Both only compare
        // branches of one lineage, so each lineage is pruned on its own, in
        // parallel; collecting in slot order keeps the survivors in the
        // order of the live set.
        let now = LifecycleMark::new(self.current_step, self.night_id);
        let current_step = self.current_step;
        let purge_enabled = stale_purge_enabled(params);
        let n_branches_before_n_scan = self.slots.n_members();
        let pruned: Vec<(usize, LineageFate<'state_lf, 'filter_config>)> = self
            .slots
            .into_slots()
            .into_par_iter()
            .map(|slot| {
                let branches = slot
                    .into_members()
                    .into_iter()
                    .map(|live| live.branch)
                    .collect();
                let survivors = n_scan_one_lineage(branches, params.n_scan, current_step);
                let n_after_n_scan = survivors.len();
                let fate = if purge_enabled {
                    purge_one_lineage(survivors, params, &engine_config.lifecycle, now)
                } else {
                    LineageFate::Kept(survivors)
                };
                (n_after_n_scan, fate)
            })
            .collect();
        let n_branches_after_n_scan = pruned.iter().map(|(n, _)| n).sum();
        PruningEvent::NScanSummary {
            n_before: n_branches_before_n_scan,
            n_after: n_branches_after_n_scan,
        }
        .emit();
        let purge = StalePurge::from_fates(pruned.into_iter().map(|(_, fate)| fate));
        if purge_enabled {
            purge.emit_summary(n_branches_after_n_scan);
        }
        let StalePurge {
            survivors: mut branches,
            archived,
            trashed,
            ..
        } = purge;
        self.archived.extend(archived);
        let n_trashed = trashed.len();
        self.trashed.extend(trashed);
        OrchestrateEvent::NightPruningSummary {
            n_branches_before_n_scan,
            n_branches_after: branches.len(),
        }
        .emit();

        let consumed_then_pruned_ids = consumed_then_pruned(
            &self.consumed_observation_ids,
            branches.iter().map(Branch::track_ids),
        );

        // Observations an existing lineage's candidate extension merely
        // *tried* tonight, but that didn't survive tonight's pruning
        // (`cap_top_b_per_lineage`/`apply_n_scan_pruning`), are not truly
        // claimed by anything: give them back to the leftover pool so a real
        // object doesn't lose its only same-night seeding chance to an
        // unrelated candidate that ultimately went nowhere. An observation
        // only ever appears in one night, so there is no later night where it
        // could be revisited.
        let truly_claimed_ids: HashSet<ObsId> = self
            .consumed_observation_ids
            .difference(&consumed_then_pruned_ids)
            .copied()
            .collect();

        let leftovers: Vec<&Observation> = night_obs
            .iter()
            .copied()
            .filter(|obs| !truly_claimed_ids.contains(obs.id()))
            .collect();
        let new_lineages = seed_new_lineages(
            &leftovers,
            self.night_id,
            &mut self.seeding,
            seeding_context,
            kalman_context,
            engine_config,
            &mut self.ids,
            self.current_step,
        )?;
        branches.extend(new_lineages);

        let report = NightReport {
            night_id: self.night_id.map(u32::from),
            step: self.current_step,
            n_visits: self.n_visits,
            lineages: lineage_night_updates(
                &branches,
                self.current_step,
                self.first_new_lineage_id,
            ),
            n_trashed,
            n_reactivated: self.n_reactivated,
            alerts: AlertCounts::default(),
        };

        Ok(BranchCollection {
            branches,
            last_night_consumed_then_pruned_ids: consumed_then_pruned_ids,
            last_night_gate_records: self.gate_records,
            current_step: self.current_step + 1,
            ids: self.ids,
            run_id: self.run_id,
            last_closed_night_id: self.last_closed_night_id,
            archived: self.archived,
            trashed: self.trashed,
            pending_command_outcomes: self.pending_command_outcomes,
            last_night_report: Some(report),
            pending_night_reports: self.pending_night_reports,
            seeding: self.seeding,
        })
    }
}

/// Remove from `trash` every lineage `selected` picks, keeping the others in
/// order.
///
/// # Returns
/// The removed lineages, in trash order.
fn take_from_trash<'s, 'b>(
    trash: &mut Vec<TrashedLineage<'s, 'b>>,
    selected: impl Fn(&TrashedLineage<'s, 'b>) -> bool,
) -> Vec<TrashedLineage<'s, 'b>> {
    let (taken, kept) = std::mem::take(trash).into_iter().partition(selected);
    *trash = kept;
    taken
}

/// A live branch, with the path its coarse pre-filter follows it along over
/// the current window.
struct LiveBranch<'state_lf, 'filter_config> {
    branch: Branch<'state_lf, 'filter_config>,
    /// Set for every branch when a window opens, and for a branch spawned
    /// during a window right after its visit (see
    /// [`prefilter_path`]); `None` only in between.
    path: Option<PrefilterPath>,
}

impl<'state_lf, 'filter_config> LiveBranch<'state_lf, 'filter_config> {
    /// `branch`, with no path yet.
    fn new(branch: Branch<'state_lf, 'filter_config>) -> Self {
        Self { branch, path: None }
    }
}

/// Where the session resolves the observer state at the ends of a window:
/// the observer of the visit being processed.
struct PrefilterObserver<'a, 'o> {
    obs_dataset: &'a ObsDataset,
    kalman_context: &'a KalmanContext,
    representative_obs: &'o Observation,
}

impl PrefilterObserver<'_, '_> {
    /// Observer heliocentric position and velocity at `epoch`, `None` when
    /// unresolved (the branches then fall back to a straight line, see
    /// [`prefilter_path`]).
    fn at(&self, epoch: f64) -> Option<(Vector3<f64>, Vector3<f64>)> {
        resolve_observer_state(
            self.obs_dataset,
            self.kalman_context,
            self.representative_obs,
            epoch,
        )
        .ok()
    }
}

/// Observer state at both ends of the current pre-filter window.
#[derive(Debug, Clone, Copy, Default)]
struct WindowObservers {
    at_start: Option<(Vector3<f64>, Vector3<f64>)>,
    at_end: Option<(Vector3<f64>, Vector3<f64>)>,
}

impl PrunableBranch for LiveBranch<'_, '_> {
    fn lineage_id(&self) -> u64 {
        self.branch.lineage_id()
    }

    fn cumulative_llr(&self) -> f64 {
        PrunableBranch::cumulative_llr(&self.branch)
    }

    fn scan_node(&self) -> u64 {
        self.branch.scan_node()
    }

    fn scan_node_step(&self) -> usize {
        self.branch.scan_node_step()
    }

    fn open_scan_window(&mut self, current_step: usize) {
        self.branch.open_scan_window(current_step);
    }
}

/// What the pre-filter of each slot of `which` may consult over `window`, in
/// the order of `which`: the union over the slot's branches of their
/// [`path_coverage`]. Computed in parallel.
fn slot_coverages(
    slots: &LineageSlots<LiveBranch<'_, '_>>,
    which: &[usize],
    window: Window,
    params: &NightAdvanceParams,
    binner: &HealpixBinner,
) -> Vec<Coverage> {
    let slots = slots.slots();
    which
        .par_iter()
        .map(|&index| slot_coverage(&slots[index], window, params, binner))
        .collect()
}

/// What the pre-filter of one lineage may consult over `window`: the union
/// of its branches' coverages.
fn slot_coverage(
    slot: &LineageSlot<LiveBranch<'_, '_>>,
    window: Window,
    params: &NightAdvanceParams,
    binner: &HealpixBinner,
) -> Coverage {
    slot.members()
        .iter()
        .map(|live| {
            let path = live.path.as_ref().expect("every indexed branch has a path");
            path_coverage(
                path,
                window,
                params.quick_reject_radius_rad,
                params.prefilter_wide_radius_rad,
                binner,
            )
        })
        .reduce(Coverage::union)
        .expect("a slot is never empty")
}

/// What one live branch did at one visit when it passed the pre-filter and
/// propagated: the branches it spawned (one per candidate plus the null
/// branch) and the gate record of the observations they consumed. Kept
/// separate from mutating the session so the per-branch work in
/// [`NightSession::advance_visit`] can run in parallel via rayon.
struct BranchAdvance<'state_lf, 'filter_config> {
    spawned: Vec<Branch<'state_lf, 'filter_config>>,
    record: GateRecord,
}

/// Apply `step` to every item; keep the results only when at least one is
/// `Some`.
///
/// Lets a visit skip, without allocating anything, the lineages none of
/// whose branches has anything to do — the vast majority.
///
/// # Returns
/// `None` when `step` gave `None` for every item; otherwise the result of
/// every item, in order.
fn map_if_any<T, R>(items: &[T], step: impl Fn(&T) -> Option<R>) -> Option<Vec<Option<R>>> {
    let mut results: Option<Vec<Option<R>>> = None;
    for (index, item) in items.iter().enumerate() {
        match (&mut results, step(item)) {
            (Some(results), result) => results.push(result),
            (None, Some(result)) => {
                let mut all = Vec::with_capacity(items.len());
                all.resize_with(index, || None);
                all.push(Some(result));
                results = Some(all);
            }
            (None, None) => {}
        }
    }
    results
}

/// Observations some lineage gated tonight (`consumed`) that ended up in no
/// surviving branch's track history — claimed by a candidate extension that
/// was itself pruned before the night closed.
///
/// Deliberately computed against live branches only, not archived arcs: a
/// lineage purged for staleness consumed none of tonight's observations
/// (that is what made it stale).
///
/// # Arguments
/// * `consumed` – Every observation gated by some lineage tonight.
/// * `surviving_tracks` – Track histories of the branches that survived the
///   night's pruning.
fn consumed_then_pruned<'a>(
    consumed: &HashSet<ObsId>,
    surviving_tracks: impl Iterator<Item = &'a [ObsId]>,
) -> HashSet<ObsId> {
    let surviving_ids: HashSet<ObsId> = surviving_tracks.flatten().copied().collect();
    consumed.difference(&surviving_ids).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumed_then_pruned_keeps_only_ids_absent_from_every_survivor() {
        let consumed: HashSet<ObsId> = [1, 2, 3, 4].into();
        let tracks: [&[ObsId]; 2] = [&[10, 1, 2], &[11, 3]];
        assert_eq!(
            consumed_then_pruned(&consumed, tracks.into_iter()),
            HashSet::from([4])
        );
    }

    #[test]
    fn consumed_then_pruned_without_survivors_returns_everything() {
        let consumed: HashSet<ObsId> = [5, 6].into();
        assert_eq!(
            consumed_then_pruned(&consumed, std::iter::empty()),
            consumed
        );
    }

    #[test]
    fn consumed_then_pruned_with_nothing_consumed_is_empty() {
        let tracks: [&[ObsId]; 1] = [&[1, 2]];
        assert!(consumed_then_pruned(&HashSet::new(), tracks.into_iter()).is_empty());
    }

    #[test]
    fn map_if_any_skips_when_nothing_happens() {
        assert_eq!(map_if_any(&[1, 2, 3], |_| None::<i32>), None);
        assert_eq!(map_if_any(&[] as &[i32], |x| Some(*x)), None);
    }

    #[test]
    fn map_if_any_keeps_every_result_once_one_is_some() {
        let even_doubled = |x: &i32| (x % 2 == 0).then_some(x * 2);
        assert_eq!(
            map_if_any(&[1, 2, 3, 4], even_doubled),
            Some(vec![None, Some(4), None, Some(8)])
        );
    }

    proptest::proptest! {
        #[test]
        fn map_if_any_is_a_map_unless_everything_is_none(
            items in proptest::collection::vec(0u8..10, 0..20),
            threshold in 0u8..11,
        ) {
            let step = |x: &u8| (*x >= threshold).then_some(u32::from(*x) + 1);
            let mapped: Vec<Option<u32>> = items.iter().map(step).collect();
            let expected = mapped.iter().any(Option::is_some).then_some(mapped);
            proptest::prop_assert_eq!(map_if_any(&items, step), expected);
        }
    }

    #[test]
    fn id_counters_above_is_one_past_each_max() {
        assert_eq!(IdCounters::above([]), IdCounters::default());
        assert_eq!(
            IdCounters::above([(7, 2), (3, 5)]),
            IdCounters {
                next_branch_id: 8,
                next_lineage_id: 6,
            }
        );
    }

    #[test]
    fn id_counters_max_is_component_wise() {
        let a = IdCounters {
            next_branch_id: 10,
            next_lineage_id: 1,
        };
        let b = IdCounters {
            next_branch_id: 4,
            next_lineage_id: 9,
        };
        assert_eq!(
            a.max(b),
            IdCounters {
                next_branch_id: 10,
                next_lineage_id: 9,
            }
        );
    }

    /// Empty collection whose last closed night is `last_closed`.
    fn closed_at(last_closed: Option<u32>) -> BranchCollection<'static, 'static> {
        BranchCollection {
            last_closed_night_id: last_closed.map(NightId),
            ..BranchCollection::empty()
        }
    }

    #[test]
    fn begin_refuses_a_night_not_after_the_last_closed_one() {
        let mut collection = closed_at(Some(5));
        for night in [4, 5] {
            let Err(refused) = NightSession::begin(collection, Some(NightId(night)), 0) else {
                panic!("night {night} must be refused");
            };
            assert!(matches!(
                refused.error,
                EngineError::NightAlreadyClosed { night_id, last_closed }
                    if night_id == NightId(night) && last_closed == NightId(5)
            ));
            assert_eq!(
                refused.collection.last_closed_night_id,
                Some(NightId(5)),
                "the refused collection is handed back untouched"
            );
            collection = *refused.collection;
        }
    }

    #[test]
    fn begin_accepts_a_later_night_and_records_it_at_close_time() {
        let session = NightSession::begin(closed_at(Some(5)), Some(NightId(6)), 0).unwrap();
        assert_eq!(session.last_closed_night_id, Some(NightId(6)));
        let session = NightSession::begin(closed_at(None), Some(NightId(0)), 0).unwrap();
        assert_eq!(session.last_closed_night_id, Some(NightId(0)));
    }

    #[test]
    fn begin_without_night_id_keeps_the_previous_last_closed_night() {
        let session = NightSession::begin(closed_at(Some(5)), None, 0).unwrap();
        assert_eq!(session.last_closed_night_id, Some(NightId(5)));
    }

    #[test]
    fn begin_starts_from_the_persisted_counters() {
        let ids = IdCounters {
            next_branch_id: 42,
            next_lineage_id: 7,
        };
        let collection = BranchCollection {
            ids,
            ..BranchCollection::empty()
        };
        assert_eq!(NightSession::begin(collection, None, 0).unwrap().ids, ids);
    }

    #[test]
    fn begin_keeps_the_run_of_the_collection() {
        let collection = BranchCollection {
            run_id: Some(RunId(7)),
            ..BranchCollection::empty()
        };
        assert_eq!(
            NightSession::begin(collection, None, 0).unwrap().run_id,
            Some(RunId(7))
        );
    }

    fn delete(id: i64, designation: &str) -> AdminCommand {
        AdminCommand {
            id,
            lineage_designation: crate::topocentric_kf::branching::BranchId(
                designation.to_string(),
            ),
            action: crate::topocentric_kf::branching::AdminAction::Delete,
        }
    }

    #[test]
    fn a_command_outside_the_trash_is_recorded_as_not_in_trash() {
        let mut session = NightSession::begin(closed_at(Some(5)), Some(NightId(6)), 3).unwrap();
        let applied = session.apply_admin_commands(&[delete(1, "FF2026ABC")]);
        assert_eq!(
            applied,
            [AppliedCommand {
                command_id: 1,
                outcome: CommandOutcome::NotInTrash,
                applied_at: LifecycleMark::new(3, Some(NightId(6))),
            }]
        );
        assert_eq!(session.pending_command_outcomes, applied);
        assert!(session.slots.is_empty() && session.archived.is_empty());
    }

    #[test]
    fn a_pending_outcome_is_carried_over_and_never_applied_again() {
        let pending = AppliedCommand {
            command_id: 1,
            outcome: CommandOutcome::Deleted,
            applied_at: LifecycleMark::new(2, Some(NightId(5))),
        };
        let collection = BranchCollection {
            pending_command_outcomes: vec![pending],
            ..closed_at(Some(5))
        };
        let mut session = NightSession::begin(collection, Some(NightId(6)), 3).unwrap();
        let applied = session.apply_admin_commands(&[delete(1, "A"), delete(2, "B")]);
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].command_id, 2);
        assert_eq!(
            session
                .pending_command_outcomes
                .iter()
                .map(|outcome| outcome.command_id)
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }
}
