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

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicU64;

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
    seeding::SeedingState,
    spacetime_bucket::{bucket::build_alert_bucket_index, healpix_binner::HealpixBinner},
    topocentric_kf::branching::{
        ArchivedTrajectory, Branch, BranchCollection,
        candidate_search::SingleBinTimeBinner,
        discovery::seed_new_lineages_from_leftovers,
        lifecycle::{
            AdminCommand, AppliedCommand, CommandOutcome, LifecycleMark, TrashedLineage,
            resolve_admin_commands,
        },
        night_report::{AlertCounts, NightReport, lineage_night_updates},
        orchestrate::{
            GateRecord, OrchestrateEvent, PrefilterAnchor, compute_prefilter_anchors,
            lineage_might_be_in_visit, resolve_observer_state, spawn_branches_for_lineage,
        },
        pruning::{
            StalePurge, apply_n_scan_pruning, archive_entry, cap_top_b_per_lineage,
            purge_stale_lineages,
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
/// [`seed_new_lineages_from_leftovers`]).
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
    /// Live branches after this visit's top-B cap.
    pub n_branches: usize,
}

/// [`NightSession::begin`] refused to open a night: the error, plus the
/// collection it was given, handed back untouched so a long-lived caller
/// (e.g. a stream consumer) keeps its state.
///
/// Converts into [`EngineError`] (dropping the collection) for callers that
/// just propagate with `?`.
pub struct NightRefused<'state_lf, 'bank_config> {
    /// Why the night was refused.
    pub error: EngineError,
    /// The collection passed to [`NightSession::begin`], unchanged (boxed
    /// to keep the `Result` small on the success path).
    pub collection: Box<BranchCollection<'state_lf, 'bank_config>>,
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
pub struct NightSession<'state_lf, 'bank_config> {
    /// Night index being advanced (N-scan / staleness bookkeeping).
    current_step: usize,
    /// The night being advanced, when the caller named it (recorded on
    /// lifecycle events, see [`LifecycleMark`]).
    night_id: Option<NightId>,
    /// What [`BranchCollection::last_closed_night_id`] becomes at
    /// [`Self::close`]: the night being advanced, or the previous value when
    /// the caller did not name the night.
    last_closed_night_id: Option<NightId>,
    /// Live branches, replaced after every resolved visit.
    branches: Vec<Branch<'state_lf, 'bank_config>>,
    /// Pre-filter origins of the lineages that entered the night, built at
    /// the first visit whose observer state resolves (see
    /// [`PrefilterAnchor`]); `None` until then.
    prefilter_anchors: Option<HashMap<u64, PrefilterAnchor>>,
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
    trashed: Vec<TrashedLineage<'state_lf, 'bank_config>>,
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

impl<'state_lf, 'bank_config> NightSession<'state_lf, 'bank_config> {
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
        collection: BranchCollection<'state_lf, 'bank_config>,
        night_id: Option<NightId>,
        current_step: usize,
    ) -> Result<Self, NightRefused<'state_lf, 'bank_config>> {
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
            branches: collection.branches,
            prefilter_anchors: None,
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

    /// Live branches right now (after the last visit's cap).
    pub fn branches(&self) -> &[Branch<'state_lf, 'bank_config>] {
        &self.branches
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
    pub fn trashed(&self) -> &[TrashedLineage<'state_lf, 'bank_config>] {
        &self.trashed
    }

    /// Apply admin commands to the trash (see
    /// [`lifecycle`](super::lifecycle)), in order:
    ///
    /// * [`AdminAction::Delete`](super::lifecycle::AdminAction::Delete): the
    ///   lineage leaves the trash and is archived with tonight's archived
    ///   trajectories (dropped without an archive in the degenerate case of
    ///   a bank without a live hypothesis, see `archive_entry`);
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
                        self.branches.push(branch);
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
        if self.branches.is_empty() {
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
                n_lineages_gated: 0,
                n_branches: self.branches.len(),
            };
        };

        // Fresh origin for tonight's coarse pre-filter — one Kepler solve per
        // incoming branch, against `predict_to`'s `n_hypotheses` solves per
        // branch per passing visit. See `PrefilterAnchor` for why
        // extrapolating from a weeks-old epoch was silently starving the
        // association.
        //
        // Anchored at the first visit whose observer state resolves, so `dt`
        // inside `lineage_might_be_in_visit` stays within one night (~8h).
        // Until that visit, every earlier one was skipped without touching
        // `branches`, so `branches` is still exactly the incoming lineages
        // here. Branches spawned later tonight need no anchor: their bank is
        // already at the visit epoch they were born at.
        let branches = &self.branches;
        let prefilter_anchors = self
            .prefilter_anchors
            .get_or_insert_with(|| compute_prefilter_anchors(branches, visit.epoch, r_obs, v_obs));

        // Built once per VISIT, reused by every lineage's cheap pre-filter,
        // candidate search and clutter-density lookup this visit.
        let visit_bucket_index = build_alert_bucket_index(
            visit.observations.iter().copied(),
            spatial_binner,
            &SingleBinTimeBinner,
        );

        // Per-lineage work is independent within a visit (each lineage only
        // ever reads its own bank) and dominated by the two-body Kepler
        // propagation in `spawn_branches_for_lineage` — parallelize across
        // lineages via rayon. The live branches are moved through, not
        // cloned: a lineage with nothing to do this visit is handed on as is,
        // so the visit never holds two copies of the branch set. `next_branch_id` is a shared atomic counter
        // (branch ids are opaque unique keys, never relied on for ordering
        // — see `branch_id.rs`); `consumed_observation_ids` can't be
        // mutated from parallel closures, so each lineage returns its own
        // consumed ids and they're merged sequentially below (cheap: a
        // `HashSet::extend`, not a bottleneck).
        let next_branch_id = AtomicU64::new(self.ids.next_branch_id);
        let current_step = self.current_step;
        let outcomes: Vec<LineageOutcome<'state_lf, 'bank_config>> =
            std::mem::take(&mut self.branches)
                .into_par_iter()
                .map(|lineage| {
                    if !lineage_might_be_in_visit(
                        &lineage,
                        prefilter_anchors.get(&lineage.branch_id),
                        visit,
                        &visit_bucket_index,
                        params,
                        spatial_binner,
                    ) {
                        // No alert anywhere near this lineage's extrapolated
                        // position — skip the two Kepler solves entirely. The
                        // lineage carries over unchanged, picked up again
                        // whenever a later visit's alerts land nearby.
                        return LineageOutcome::Unchanged(lineage);
                    }

                    match spawn_branches_for_lineage(
                        &lineage,
                        &visit_bucket_index,
                        visit.epoch,
                        r_obs,
                        v_obs,
                        params,
                        spatial_binner,
                        &next_branch_id,
                        current_step,
                    ) {
                        Some((spawned, consumed)) => LineageOutcome::Spawned(
                            spawned,
                            GateRecord {
                                lineage_id: lineage.lineage_id,
                                nights_since_seed: current_step
                                    .saturating_sub(lineage.last_real_update_step),
                                gated_obs_ids: consumed,
                                n_hypotheses: lineage.bank.len(),
                                n_steps: lineage.bank.n_steps(),
                            },
                        ),
                        // Every hypothesis in the bank failed to propagate this
                        // visit (rare, but not impossible — see
                        // `outfit_propagate_universal_failures.md`). Treat it
                        // like "no candidate nearby": carry the lineage over
                        // unchanged rather than losing its whole track history.
                        None => LineageOutcome::Unchanged(lineage),
                    }
                })
                .collect();
        self.ids.next_branch_id = next_branch_id.into_inner();

        let mut n_lineages_gated = 0;
        let mut visit_branches = Vec::new();
        for outcome in outcomes {
            match outcome {
                LineageOutcome::Unchanged(branch) => visit_branches.push(branch),
                LineageOutcome::Spawned(spawned, record) => {
                    n_lineages_gated += 1;
                    visit_branches.extend(spawned);
                    self.consumed_observation_ids
                        .extend(record.gated_obs_ids.iter().copied());
                    self.gate_records.push(record);
                }
            }
        }

        // Top-B pruning after every visit — branch counts multiply at every
        // branching event; left unbounded across a night's worth of visits
        // this would explode long before the night ends.
        self.branches = cap_top_b_per_lineage(visit_branches, params.branch_cap);

        VisitOutcome {
            observer_resolved: true,
            n_lineages_gated,
            n_branches: self.branches.len(),
        }
    }

    /// Close the night: N-scan pruning and stale-lineage purge, then seed new
    /// lineages from the observations no surviving branch claimed.
    ///
    /// # Arguments
    /// * `night_obs` – Every observation of the night, in the order discovery
    ///   should see them (the batch path passes the dataset's night order).
    ///   Observations that reached no [`Self::advance_visit`] call (e.g. a
    ///   streaming consumer's late alerts) belong here too: they simply land
    ///   in the leftover pool.
    /// * `obs_dataset`, `kalman_context`, `engine_config`, `spatial_binner` –
    ///   Same context as the visits; `engine_config` supplies both the
    ///   pruning and the discovery parameters.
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
    /// Propagates a discovery failure (see [`seed_new_lineages_from_leftovers`]).
    pub fn close(
        mut self,
        night_obs: &[&Observation],
        obs_dataset: &ObsDataset,
        kalman_context: &'state_lf KalmanContext,
        engine_config: &'bank_config EngineConfig,
        spatial_binner: &HealpixBinner,
    ) -> Result<BranchCollection<'state_lf, 'bank_config>, EngineError> {
        let params = &engine_config.advance_params;

        // N-scan stays at night granularity: one call, after every visit this
        // night has been folded in.
        let n_branches_before_n_scan = self.branches.len();
        let branches = apply_n_scan_pruning(self.branches, params.n_scan, self.current_step);
        let StalePurge {
            survivors: mut branches,
            archived,
            trashed,
        } = purge_stale_lineages(
            branches,
            params,
            &engine_config.lifecycle,
            LifecycleMark::new(self.current_step, self.night_id),
        );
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

        // Separate, differently-binned index — built once inside
        // `build_kf_bank_collection_from_observations` (see `discovery`
        // module docs).
        let new_lineages = seed_new_lineages_from_leftovers(
            night_obs,
            &truly_claimed_ids,
            obs_dataset,
            kalman_context,
            engine_config,
            spatial_binner,
            &mut self.ids.next_lineage_id,
            &mut self.ids.next_branch_id,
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

/// Outcome of checking one lineage against one visit — either it carries
/// over unchanged (no candidate nearby), or it spawned branches plus the
/// gate record of the observations they consumed. Kept separate from
/// mutating shared state directly so the per-lineage work in
/// [`NightSession::advance_visit`] can run in parallel via rayon.
enum LineageOutcome<'state_lf, 'bank_config> {
    Unchanged(Branch<'state_lf, 'bank_config>),
    Spawned(Vec<Branch<'state_lf, 'bank_config>>, GateRecord),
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
        assert!(session.branches.is_empty() && session.archived.is_empty());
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
