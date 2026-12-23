//! A single candidate association history for one tracked object.

use photom::observation_dataset::{ObsId, observation::Observation};

use crate::tracking::{
    branch_id::{self, BranchId},
    lifecycle::LifecycleMark,
    lineage_filter::{
        FilterModel, LineageFilter, LineageFilterSnapshot, PredictedFilter, Rejection,
    },
};

/// One candidate history for a single object: a Kalman filter plus the
/// cumulative log-likelihood-ratio (LLR) that justifies it against the
/// clutter/no-detection background.
///
/// A `Branch` is produced once per candidate observation (or the null
/// hypothesis) each time a filter's search region contains candidates. The
/// ambiguity between associations lives across branches; each branch
/// carries a single [`LineageFilter`].
#[derive(Clone)]
pub struct Branch {
    /// Kalman filter of this branch (after [`PredictedFilter::branch_with`] or
    /// [`PredictedFilter::branch_null`]).
    pub filter: LineageFilter,
    /// Cumulative log-LR since this lineage's root branch.
    pub cumulative_llr: f64,
    /// Identity of the root branch this branch ultimately traces back to — distinct from `branch_id` (this specific candidate
    /// history). Used to group sibling branches for top-B pruning.
    pub lineage_id: u64,
    /// `branch_id` of the branch this one was spawned from.
    pub parent_branch_id: u64,
    /// Stable id of this branch.
    pub branch_id: u64,
    /// `branch_id` of the ancestor branch that anchors the current N-scan
    /// window (see [`ancestor_creation_step`](Self::ancestor_creation_step)).
    pub ancestor_at_scan_horizon: u64,
    /// Night index at which `ancestor_at_scan_horizon` was last reset.
    ///
    /// Paired with `ancestor_at_scan_horizon`, this lets
    /// [`n_scan_one_lineage`](super::pruning::n_scan_one_lineage) decide
    /// *when* the N-scan window has elapsed and the horizon should roll
    /// forward, without retaining the full branch tree.
    pub ancestor_creation_step: usize,
    /// Night index at which this lineage's filter last consumed a real
    /// (non-null) observation — as opposed to `ancestor_creation_step`, which
    /// tracks the N-scan window anchor. Left unchanged by `from_null` (a
    /// "blank observation night" never counts as a real update), so
    /// `current_step - last_real_update_step` is the lineage's staleness
    /// age, consumed by
    /// [`purge_one_lineage`](super::pruning::purge_one_lineage) —
    /// unless a later reactivation moved its origin (see
    /// [`Self::staleness_origin`]).
    pub last_real_update_step: usize,
    /// Count of real (non-null) observations this lineage has consumed since
    /// [`Self::from_seed_orbit`] (which counts the seed arc's detections) —
    /// incremented by [`Self::from_observation`], left unchanged by
    /// [`Self::from_null`]. Lets a diagnostic normalize `cumulative_llr` by
    /// evidence volume (`cumulative_llr / n_real_updates`) instead of reading
    /// the raw sum, which conflates a lineage's *coasting duration* (more
    /// null-branch penalties) with the *quality* of its evidence — see
    /// `stale_llr_floor` calibration in `fink-fat-eval`'s
    /// `print_coasting_llr_by_class`.
    pub n_real_updates: usize,
    /// Count of distinct nights on which this lineage consumed a real
    /// observation, its founding nights included: [`Self::from_seed_orbit`]
    /// starts it at the seed arc's nights, [`Self::from_observation`] adds
    /// one when its night differs from the parent's last real update,
    /// [`Self::from_null`] leaves it unchanged. One of the two protection criteria of
    /// [`classify`](super::lifecycle::classify).
    pub n_nights: usize,
    /// When an admin last took this lineage out of the trash (see
    /// [`lifecycle`](super::lifecycle)); `None` if never. Copied by every
    /// descendant, it moves the origin of the staleness age (see
    /// [`Self::staleness_origin`]).
    pub reactivated_at: Option<LifecycleMark>,
    /// Human-readable, deterministic id shared by every branch in this
    /// lineage (`FF{YYYY}{suffix}` — see
    /// [`branch_id::lineage_designation`]). Unlike `lineage_id`/`branch_id`,
    /// this is stable across process runs: recomputing the same input data
    /// reproduces the same id. Groups sibling candidates for the same
    /// tracked object; use [`Self::designation`] for a per-branch unique id
    /// suitable as a `trajectory_id` when persisting to disk.
    pub lineage_designation: BranchId,
}

/// Owned, borrow-free snapshot of a [`Branch`], for persisting a
/// [`BranchCollection`](super::BranchCollection) to disk across nights (see
/// [`Branch::to_snapshot`]).
#[derive(Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BranchSnapshot {
    pub filter: LineageFilterSnapshot,
    pub cumulative_llr: f64,
    pub lineage_id: u64,
    pub parent_branch_id: u64,
    pub branch_id: u64,
    pub ancestor_at_scan_horizon: u64,
    pub ancestor_creation_step: usize,
    pub last_real_update_step: usize,
    pub n_real_updates: usize,
    pub n_nights: usize,
    pub reactivated_at: Option<LifecycleMark>,
    pub lineage_designation: BranchId,
}

impl Branch {
    /// Convert to an owned, borrow-free snapshot suitable for on-disk
    /// persistence (see [`BranchSnapshot`]).
    pub fn to_snapshot(&self) -> BranchSnapshot {
        BranchSnapshot {
            filter: self.filter.to_snapshot(),
            cumulative_llr: self.cumulative_llr,
            lineage_id: self.lineage_id,
            parent_branch_id: self.parent_branch_id,
            branch_id: self.branch_id,
            ancestor_at_scan_horizon: self.ancestor_at_scan_horizon,
            ancestor_creation_step: self.ancestor_creation_step,
            last_real_update_step: self.last_real_update_step,
            n_real_updates: self.n_real_updates,
            n_nights: self.n_nights,
            reactivated_at: self.reactivated_at,
            lineage_designation: self.lineage_designation.clone(),
        }
    }

    /// Rebuild a [`Branch`] from `snapshot`.
    pub fn from_snapshot(snapshot: BranchSnapshot) -> Self {
        Self {
            filter: LineageFilter::from_snapshot(snapshot.filter),
            cumulative_llr: snapshot.cumulative_llr,
            lineage_id: snapshot.lineage_id,
            parent_branch_id: snapshot.parent_branch_id,
            branch_id: snapshot.branch_id,
            ancestor_at_scan_horizon: snapshot.ancestor_at_scan_horizon,
            ancestor_creation_step: snapshot.ancestor_creation_step,
            last_real_update_step: snapshot.last_real_update_step,
            n_real_updates: snapshot.n_real_updates,
            n_nights: snapshot.n_nights,
            reactivated_at: snapshot.reactivated_at,
            lineage_designation: snapshot.lineage_designation,
        }
    }
}

impl Branch {
    /// Create the root branch of a lineage started from a seed orbit
    /// ([`filter_from_orbit`](crate::tracking::seed::filter_from_orbit)):
    /// its own lineage, zero cumulative LLR, anchoring its own N-scan
    /// horizon, the whole seed arc as founding evidence.
    ///
    /// # Arguments
    /// * `filter` – The filter, run through every detection of the arc.
    /// * `lineage_id`, `branch_id` – Identity assigned by the caller (see the
    ///   per-night orchestrator's monotonic id counters).
    /// * `current_step` – Night index this lineage is born on; seeds
    ///   `last_real_update_step` so a freshly discovered lineage starts at
    ///   age zero, not "already stale".
    /// * `n_nights` – Nights of the arc.
    pub fn from_seed_orbit(
        filter: LineageFilter,
        lineage_id: u64,
        branch_id: u64,
        current_step: usize,
        n_nights: usize,
    ) -> Self {
        let lineage_designation =
            branch_id::lineage_designation(filter.track_ids(), filter.kf().epoch());
        // Every detection but the first is a real update, the first two
        // counting as one, as for a pair seed.
        let n_real_updates = filter.track_ids().len().saturating_sub(1).max(1);
        Self {
            filter,
            cumulative_llr: 0.0,
            lineage_id,
            parent_branch_id: branch_id,
            branch_id,
            ancestor_at_scan_horizon: branch_id,
            ancestor_creation_step: 0,
            last_real_update_step: current_step,
            n_real_updates,
            n_nights,
            reactivated_at: None,
            lineage_designation,
        }
    }

    /// Spawn an "observation branch": `predicted` (the parent's filter,
    /// [`LineageFilter::predict_to`]'d) associated with `obs`.
    ///
    /// # Arguments
    /// * `predicted` – The parent branch's filter, propagated once to
    ///   `obs`'s epoch (shared across every candidate branch spawned at this
    ///   visit — see [`LineageFilter::predict_to`]).
    /// * `model` – The filter's settings (gate, Kalman tuning).
    /// * `parent` – Branch this one is spawned from; supplies
    ///   `cumulative_llr`, lineage/ancestry bookkeeping.
    /// * `obs` – The candidate observation.
    /// * `llr_delta` – This candidate's LLR contribution, from
    ///   [`observation_llr_delta`](super::association::score::observation_llr_delta).
    /// * `branch_id` – Id assigned to the new branch.
    /// * `current_step` – Current night index; recorded as
    ///   `last_real_update_step` since this branch just consumed a real
    ///   observation.
    ///
    /// # Errors
    /// The [`Rejection`] of [`PredictedFilter::branch_with`]: `obs` is outside
    /// the filter's gate, or the update failed. This candidate history is
    /// not viable.
    pub fn from_observation(
        predicted: &PredictedFilter<'_>,
        model: FilterModel<'_>,
        parent: &Branch,
        obs: &Observation,
        llr_delta: f64,
        branch_id: u64,
        current_step: usize,
    ) -> Result<Self, Rejection> {
        let filter = predicted.branch_with(model, obs)?;
        Ok(Self::from_update(
            filter,
            parent,
            llr_delta,
            branch_id,
            current_step,
        ))
    }

    /// Spawn the branch of `parent` whose filter, `filter`, has just been
    /// updated with a real observation (see
    /// [`PredictedFilter::branch_with_innovation`]): the bookkeeping of
    /// [`Branch::from_observation`] without the gate, already applied by
    /// the caller.
    pub fn from_update(
        filter: LineageFilter,
        parent: &Branch,
        llr_delta: f64,
        branch_id: u64,
        current_step: usize,
    ) -> Self {
        Self {
            filter,
            cumulative_llr: parent.cumulative_llr + llr_delta,
            lineage_id: parent.lineage_id,
            parent_branch_id: parent.branch_id,
            branch_id,
            ancestor_at_scan_horizon: parent.ancestor_at_scan_horizon,
            ancestor_creation_step: parent.ancestor_creation_step,
            last_real_update_step: current_step,
            n_real_updates: parent.n_real_updates + 1,
            n_nights: parent.n_nights + usize::from(current_step != parent.last_real_update_step),
            reactivated_at: parent.reactivated_at,
            lineage_designation: parent.lineage_designation.clone(),
        }
    }

    /// Spawn the "null" (missed-detection) branch: `predicted` left
    /// unassociated at this visit.
    ///
    /// # Arguments
    /// * `predicted` – The parent branch's filter, propagated to the
    ///   target epoch (see [`LineageFilter::predict_to`]).
    /// * `parent` – Branch this one is spawned from.
    /// * `llr_delta` – From
    ///   [`null_branch_llr_delta`](super::association::score::null_branch_llr_delta).
    /// * `branch_id` – Id assigned to the new branch.
    pub fn from_null(
        predicted: &PredictedFilter<'_>,
        parent: &Branch,
        llr_delta: f64,
        branch_id: u64,
    ) -> Self {
        Self {
            filter: predicted.branch_null(),
            cumulative_llr: parent.cumulative_llr + llr_delta,
            lineage_id: parent.lineage_id,
            parent_branch_id: parent.branch_id,
            branch_id,
            ancestor_at_scan_horizon: parent.ancestor_at_scan_horizon,
            ancestor_creation_step: parent.ancestor_creation_step,
            // A blank observation night never counts as a real update — kept
            // unchanged so `current_step - last_real_update_step` measures
            // this lineage's true staleness age (see `purge_one_lineage`).
            last_real_update_step: parent.last_real_update_step,
            // Unchanged, same reasoning as `last_real_update_step` above.
            n_real_updates: parent.n_real_updates,
            n_nights: parent.n_nights,
            reactivated_at: parent.reactivated_at,
            lineage_designation: parent.lineage_designation.clone(),
        }
    }

    /// Night index the staleness age is counted from: the last real update,
    /// or the last reactivation when later (a lineage just taken out of the
    /// trash starts at age zero, see [`lifecycle`](super::lifecycle)).
    pub fn staleness_origin(&self) -> usize {
        self.reactivated_at
            .map_or(self.last_real_update_step, |mark| {
                mark.step.max(self.last_real_update_step)
            })
    }

    /// Association history of this branch's filter, in chronological order.
    pub fn track_ids(&self) -> &[ObsId] {
        self.filter.track_ids()
    }

    /// Human-readable id unique to this branch's exact association history
    /// (`{lineage_designation}-{suffix}`), suitable as a `trajectory_id` when
    /// persisting `(trajectory_id, observation_id)` rows to disk: two
    /// branches that have consumed different observations always get
    /// different ids. A "null" branch shares its parent's id, since it
    /// covers exactly the same observation set.
    ///
    /// Computed on demand rather than stored, since it depends only on
    /// `lineage_designation` (fixed at the lineage's root) and this branch's own
    /// (also fixed) `track_ids`.
    pub fn designation(&self) -> BranchId {
        branch_id::branch_designation(&self.lineage_designation, self.track_ids())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine_config::lineage_filter_config::LineageFilterConfig,
        kalman::{
            KalmanConfig,
            test_support::{T0, observer_at},
        },
        tracking::test_support::{detection, main_belt_lineage, root_branch},
    };

    /// A root at night `step`, its prediction to `T0 + 1`, and a detection
    /// on the prediction.
    fn scenario<R>(
        step: usize,
        run: impl FnOnce(&Branch, &PredictedFilter<'_>, &Observation) -> R,
    ) -> R {
        let root = root_branch(main_belt_lineage(10), 42, step);
        let prediction = root
            .filter
            .predict_to(&KalmanConfig::default(), T0 + 1.0, &observer_at(T0 + 1.0))
            .expect("the scenario propagates");
        let state = prediction.kf().state();
        let obs = detection(11, state[0], state[1], T0 + 1.0, 20.0);
        run(&root, &prediction, &obs)
    }

    fn model<'a>(kalman: &'a KalmanConfig, lineage: &'a LineageFilterConfig) -> FilterModel<'a> {
        FilterModel { kalman, lineage }
    }

    #[test]
    fn an_observation_branch_counts_a_real_update() {
        let (kalman, lineage) = (KalmanConfig::default(), LineageFilterConfig::default());
        scenario(3, |root, prediction, obs| {
            let child = Branch::from_observation(
                prediction,
                model(&kalman, &lineage),
                root,
                obs,
                2.5,
                99,
                4,
            )
            .expect("inside the gate");

            assert_eq!(child.branch_id, 99);
            assert_eq!(child.parent_branch_id, root.branch_id);
            assert_eq!(child.lineage_id, root.lineage_id);
            assert_eq!(child.lineage_designation, root.lineage_designation);
            assert_eq!(
                child.ancestor_at_scan_horizon,
                root.ancestor_at_scan_horizon
            );
            assert_eq!(child.ancestor_creation_step, root.ancestor_creation_step);
            assert_eq!(child.cumulative_llr, root.cumulative_llr + 2.5);
            assert_eq!(child.last_real_update_step, 4);
            assert_eq!(child.n_real_updates, root.n_real_updates + 1);
            assert_eq!(child.n_nights, root.n_nights + 1);
            assert_eq!(child.track_ids(), &[10, 11]);
            assert_ne!(child.designation(), root.designation());
        });
    }

    #[test]
    fn a_second_update_on_the_same_night_adds_no_night() {
        let (kalman, lineage) = (KalmanConfig::default(), LineageFilterConfig::default());
        scenario(3, |root, prediction, obs| {
            let child = Branch::from_observation(
                prediction,
                model(&kalman, &lineage),
                root,
                obs,
                0.0,
                99,
                3,
            )
            .expect("inside the gate");
            assert_eq!(child.n_nights, root.n_nights);
            assert_eq!(child.n_real_updates, root.n_real_updates + 1);
        });
    }

    #[test]
    fn a_null_branch_counts_nothing() {
        scenario(3, |root, prediction, _| {
            let child = Branch::from_null(prediction, root, -1.5, 77);

            assert_eq!(child.branch_id, 77);
            assert_eq!(child.parent_branch_id, root.branch_id);
            assert_eq!(child.cumulative_llr, root.cumulative_llr - 1.5);
            assert_eq!(child.last_real_update_step, root.last_real_update_step);
            assert_eq!(child.n_real_updates, root.n_real_updates);
            assert_eq!(child.n_nights, root.n_nights);
            assert_eq!(child.track_ids(), root.track_ids());
            // Same observations, same designation.
            assert_eq!(child.designation(), root.designation());
        });
    }

    #[test]
    fn a_gated_detection_spawns_no_branch() {
        let (kalman, lineage) = (KalmanConfig::default(), LineageFilterConfig::default());
        scenario(3, |root, prediction, obs| {
            let far = detection(
                12,
                obs.equ_coord().ra,
                obs.equ_coord().dec + 1f64.to_radians(),
                T0 + 1.0,
                20.0,
            );
            let result = Branch::from_observation(
                prediction,
                model(&kalman, &lineage),
                root,
                &far,
                0.0,
                99,
                4,
            );
            assert!(matches!(result, Err(Rejection::Gated { .. })));
        });
    }

    #[test]
    fn the_staleness_origin_is_the_later_of_update_and_reactivation() {
        let mut branch = root_branch(main_belt_lineage(1), 1, 5);
        assert_eq!(branch.staleness_origin(), 5);

        branch.reactivated_at = Some(LifecycleMark {
            step: 3,
            night_id: None,
        });
        assert_eq!(branch.staleness_origin(), 5);

        branch.reactivated_at = Some(LifecycleMark {
            step: 9,
            night_id: Some(20_260_101),
        });
        assert_eq!(branch.staleness_origin(), 9);
    }

    #[test]
    fn the_snapshot_round_trip_keeps_every_field() {
        let mut branch = root_branch(main_belt_lineage(1), 4, 2);
        branch.cumulative_llr = 3.25;
        branch.reactivated_at = Some(LifecycleMark {
            step: 6,
            night_id: Some(7),
        });

        let back = Branch::from_snapshot(branch.to_snapshot());

        assert!(back.filter.kf() == branch.filter.kf());
        assert_eq!(back.track_ids(), branch.track_ids());
        assert_eq!(back.cumulative_llr, branch.cumulative_llr);
        assert_eq!(back.lineage_id, branch.lineage_id);
        assert_eq!(back.parent_branch_id, branch.parent_branch_id);
        assert_eq!(back.branch_id, branch.branch_id);
        assert_eq!(
            back.ancestor_at_scan_horizon,
            branch.ancestor_at_scan_horizon
        );
        assert_eq!(back.ancestor_creation_step, branch.ancestor_creation_step);
        assert_eq!(back.last_real_update_step, branch.last_real_update_step);
        assert_eq!(back.n_real_updates, branch.n_real_updates);
        assert_eq!(back.n_nights, branch.n_nights);
        assert_eq!(back.reactivated_at, branch.reactivated_at);
        assert_eq!(back.lineage_designation, branch.lineage_designation);
    }
}
