//! Cross-bank pruning: top-B cap and N-scan window.
//!
//! Applied every night, immediately after branching and scoring, so the
//! number of live branches never grows unbounded between nights (see
//! `kalman_update_instruction.md`). This is a **separate** pass over
//! `Vec<Branch>`, distinct from the existing intra-bank pruning in
//! [`KFBank`](crate::topocentric_kf::kalman_bank::KFBank) (which operates on
//! `Vec<Hypothesis>` within a single bank).

use std::hash::Hash;

use ahash::AHashMap;

use crate::engine_config::{
    lifecycle_config::LifecycleConfig, night_advance_params::NightAdvanceParams,
};
use crate::topocentric_kf::branching::archive::ArchivedTrajectory;
use crate::topocentric_kf::branching::best_branch::take_best_branch;
use crate::topocentric_kf::branching::branch::Branch;
use crate::topocentric_kf::branching::lifecycle::{
    LifecycleMark, LineageClass, TrashedLineage, classify_branch, classify_lineage,
};

use crate::logging::LogTarget;

/// Structured log events for cross-bank pruning (top-B cap, N-scan window).
/// See [`crate::logging`] for the `.emit()` pattern.
pub enum PruningEvent {
    TopBSummary {
        n_before: usize,
        n_after: usize,
        n_lineages: usize,
    },
    NScanSummary {
        n_before: usize,
        n_after: usize,
    },
    StaleLineagePurgeSummary {
        n_before: usize,
        n_after: usize,
        n_lineages_purged: usize,
        /// How many of `n_lineages_purged` had their reconstruction retained
        /// as an [`ArchivedTrajectory`] rather than discarded — see
        /// [`purge_stale_lineages`].
        n_lineages_archived: usize,
        /// How many of `n_lineages_purged` were protected and moved to the
        /// trash instead (see [`lifecycle`](super::lifecycle)).
        n_lineages_trashed: usize,
    },
}

crate::impl_log_target!(
    PruningEvent,
    "pruning",
    "Cross-bank pruning: top-B cap per lineage and N-scan window",
    [tracing::Level::DEBUG]
);

impl PruningEvent {
    pub fn emit(&self) {
        use PruningEvent::*;
        match self {
            TopBSummary {
                n_before,
                n_after,
                n_lineages,
            } => tracing::debug!(
                target: PruningEvent::TARGET, n_before, n_after, n_lineages, "Top-B cap per lineage"
            ),
            NScanSummary { n_before, n_after } => tracing::debug!(
                target: PruningEvent::TARGET, n_before, n_after, "N-scan pruning"
            ),
            StaleLineagePurgeSummary {
                n_before,
                n_after,
                n_lineages_purged,
                n_lineages_archived,
                n_lineages_trashed,
            } => tracing::debug!(
                target: PruningEvent::TARGET, n_before, n_after, n_lineages_purged, n_lineages_archived, n_lineages_trashed, "Stale lineage purge"
            ),
        }
    }
}

/// Keep at most `cap` branches per lineage, sorted by descending
/// `cumulative_llr`.
///
/// Mirrors `KFBank`'s intra-bank sort-and-truncate cap, but grouped by
/// `lineage_id` across banks instead of by hypothesis within one bank.
///
/// # Arguments
/// * `branches` – All branches spawned this night, across every lineage.
/// * `cap` – `B`, typically 3–5 (see design doc).
///
/// # Returns
/// The surviving branches.
pub fn cap_top_b_per_lineage<'state_lf, 'bank_config>(
    branches: Vec<Branch<'state_lf, 'bank_config>>,
    cap: usize,
) -> Vec<Branch<'state_lf, 'bank_config>> {
    let n_before = branches.len();
    let by_lineage = group_in_first_seen_order(branches, |branch| branch.lineage_id);
    let n_lineages = by_lineage.len();

    let survivors: Vec<_> = by_lineage
        .into_iter()
        .flat_map(|mut lineage_branches| {
            lineage_branches.sort_by(|a, b| b.cumulative_llr.total_cmp(&a.cumulative_llr));
            lineage_branches.truncate(cap.max(1));
            lineage_branches
        })
        .collect();

    PruningEvent::TopBSummary {
        n_before,
        n_after: survivors.len(),
        n_lineages,
    }
    .emit();

    survivors
}

/// N-scan pruning: for every branch-tree node exactly `n_scan` nights old,
/// keep only the descendant with the best `cumulative_llr` and discard its
/// siblings.
///
/// Implementation note: rather than walking a fully retained branch tree,
/// each [`Branch`] carries `ancestor_at_scan_horizon` (the id of the ancestor
/// anchoring the current window) and `ancestor_creation_step` (when that
/// anchor was set). Grouping by `(lineage_id, ancestor_at_scan_horizon)`
/// recovers "same node N nights ago" without retaining history; once a
/// group's anchor is `n_scan` nights old, the surviving branch becomes the
/// new anchor for the next window.
///
/// # Arguments
/// * `branches` – Live branches, already capped by
///   [`cap_top_b_per_lineage`].
/// * `n_scan` – Scan-back window in nights (design doc recommends 1,
///   occasionally 2).
/// * `current_step` – Current night index.
///
/// # Returns
/// Surviving branches: one per `(lineage_id, ancestor_at_scan_horizon)`
/// group, with the horizon rolled forward for groups that reached the
/// window.
pub fn apply_n_scan_pruning<'state_lf, 'bank_config>(
    branches: Vec<Branch<'state_lf, 'bank_config>>,
    n_scan: usize,
    current_step: usize,
) -> Vec<Branch<'state_lf, 'bank_config>> {
    let n_before = branches.len();
    let by_horizon_node = group_in_first_seen_order(branches, |branch| {
        (branch.lineage_id, branch.ancestor_at_scan_horizon)
    });

    let survivors: Vec<_> = by_horizon_node
        .into_iter()
        .flat_map(|node_branches| {
            // All members of a group share the same `ancestor_creation_step`
            // by construction (`Branch::from_observation`/`from_null` copy
            // the parent's fields unchanged) — read it off any member.
            let anchor_age = node_branches
                .first()
                .map(|b| current_step.saturating_sub(b.ancestor_creation_step))
                .unwrap_or(0);

            if anchor_age >= n_scan {
                let mut survivor = best_by_cumulative_llr(node_branches);
                survivor.ancestor_at_scan_horizon = survivor.branch_id;
                survivor.ancestor_creation_step = current_step;
                vec![survivor]
            } else {
                node_branches
            }
        })
        .collect();

    PruningEvent::NScanSummary {
        n_before,
        n_after: survivors.len(),
    }
    .emit();

    survivors
}

/// Which staleness test removed a lineage from the live set (see
/// [`stale_reason`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum StaleReason {
    /// Coasted at least `max_lineage_lifetime_nights` with its best
    /// `cumulative_llr` at or below `stale_llr_floor`.
    LowLlr,
    /// Coasted at least `hard_stale_nights`, whatever its LLR.
    HardAge,
}

impl StaleReason {
    /// The reason as stored in `lineage_status.trash_reason`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LowLlr => "stale_low_llr",
            Self::HardAge => "stale_hard_age",
        }
    }
}

/// Pure decision for [`purge_stale_lineages`]: is this lineage a stale
/// zombie that should leave the live set, and by which test?
///
/// Two tests, either one is enough:
///
/// * [`StaleReason::LowLlr`] — staleness pruning is enabled
///   (`max_lifetime_nights != 0`), the lineage has coasted at least
///   `max_lifetime_nights` nights without a real update (`age`), **and** its
///   best branch's `best_llr` is not strictly above `stale_llr_floor`;
/// * [`StaleReason::HardAge`] — `hard_stale_nights` is set (and not `0`) and
///   `age` reached it, whatever the LLR.
///
/// When both fire, [`StaleReason::LowLlr`] is reported: the engine's own
/// scoring condemned the lineage, the age alone would have too.
///
/// The LLR test is written via `partial_cmp` (`!= Some(Greater)`) rather than
/// `best_llr <= stale_llr_floor` on purpose: it treats a **non-finite** score
/// as prunable. A numerically collapsed lineage scores `-inf` (already `<=`
/// any floor) or, when a near-singular innovation covariance turns a `+inf`
/// likelihood delta against a `-inf` null delta, `NaN` — and `NaN <= floor`
/// is `false`, which would let the very worst zombies *escape* the purge.
/// `NaN.partial_cmp(&floor)` is `None`, which is `!= Some(Greater)`, so they
/// are pruned; `+inf` (a genuinely over-confident but finite-evidence
/// lineage) compares `Greater` and is kept.
pub fn stale_reason(
    age: usize,
    best_llr: f64,
    max_lifetime_nights: usize,
    stale_llr_floor: f64,
    hard_stale_nights: Option<usize>,
) -> Option<StaleReason> {
    let scored = max_lifetime_nights != 0
        && age >= max_lifetime_nights
        && best_llr.partial_cmp(&stale_llr_floor) != Some(std::cmp::Ordering::Greater);

    // The unconditional arm. It ignores `best_llr` entirely, which is the
    // point: measured on a full run the LLR classes do not separate (exotic
    // p25 = -0.69 against noise p25 = -1.39), so any floor strict enough to
    // remove noise removes the same share of NEOs and Centaurs. Age is the one
    // criterion that cannot be biased against a population.
    let hard = hard_stale_nights.is_some_and(|limit| limit != 0 && age >= limit);

    if scored {
        Some(StaleReason::LowLlr)
    } else if hard {
        Some(StaleReason::HardAge)
    } else {
        None
    }
}

/// What [`purge_stale_lineages`] did with the night's branches.
pub struct StalePurge<'state_lf, 'bank_config> {
    /// Branches still propagated.
    pub survivors: Vec<Branch<'state_lf, 'bank_config>>,
    /// Reconstructions of the stale seeds and young lineages credible enough
    /// to keep.
    pub archived: Vec<ArchivedTrajectory>,
    /// The stale protected lineages, moved to the trash.
    pub trashed: Vec<TrashedLineage<'state_lf, 'bank_config>>,
}

/// Stop propagating every lineage whose freshest branch hasn't consumed a
/// real observation in at least `max_lifetime_nights` nights **and** whose
/// best branch's `cumulative_llr` has fallen to or below `stale_llr_floor` —
/// the whole `lineage_id` leaves the live set, not just its weakest branches.
///
/// Unlike [`cap_top_b_per_lineage`]/[`apply_n_scan_pruning`], which trim the
/// width of a lineage's branch tree, this removes an entire lineage.
/// Age alone is not a safe trigger: [`null_branch_llr_delta`](super::llr_score::null_branch_llr_delta)
/// barely penalizes (or, when the lineage falls outside a visit's footprint
/// entirely, doesn't touch at all) a lineage predicted too faint or
/// currently unobservable to expect a detection — exactly the case of a
/// real object going quiet for a long, legitimate stretch (weather, lunar
/// phase, orbital geometry). Requiring the LLR floor too means only a
/// lineage whose own scoring judges it *less plausible than the clutter
/// background* is dropped, regardless of how long it's been stale.
///
/// # Leaving the live set is not the same as being discarded
///
/// Removing a lineage from the live set is about **cost and contamination**:
/// a coasting zombie keeps widening its error box, keeps mis-associating, and
/// keeps paying a full [`KFBank`](crate::topocentric_kf::kalman_bank::KFBank)
/// propagation every visit. None of that requires throwing away what it
/// already reconstructed. So a lineage credible enough to be worth reporting
/// (at least `archive_min_real_updates` real observations) leaves as an
/// [`ArchivedTrajectory`] — its association history preserved, its Kalman
/// state dropped — while the rest is discarded outright.
///
/// This split matters: measured on a 200-night run, purging without archiving
/// removed ~52 000 contaminated reconstructions (the goal) but also erased
/// 37 561 valid ones (pure collateral).
///
/// # Protected lineages go to the trash
///
/// A stale lineage whose class is [`LineageClass::Protected`] (see
/// [`classify_lineage`]) is neither archived nor discarded: its best
/// protected branch, bank included, leaves as a [`TrashedLineage`], and only
/// an admin command takes it out (see [`lifecycle`](super::lifecycle)). The
/// best *protected* branch rather than the best overall, so that a
/// reactivated lineage is still protected and goes back to the trash if it
/// goes stale again.
///
/// # Staleness age
///
/// Counted from the freshest [`Branch::staleness_origin`] of the lineage:
/// its last real update, or its reactivation when later.
///
/// # Arguments
/// * `branches` – Live branches, already capped by [`cap_top_b_per_lineage`]
///   and [`apply_n_scan_pruning`].
/// * `params` – Reads the staleness tests (`max_lineage_lifetime_nights`,
///   `stale_llr_floor`, `hard_stale_nights`, see [`stale_reason`]) and
///   `archive_min_real_updates`, the minimum real observations a purged
///   seed or young lineage must have consumed to be archived rather than
///   discarded. Both tests disabled turns this pass off.
/// * `lifecycle` – Thresholds of the protected class.
/// * `now` – Current night index and night, recorded on trashed lineages.
///
/// # Returns
/// The [`StalePurge`]: the branches still propagated (every branch of a
/// lineage not stale, unchanged), the archived reconstructions and the
/// trashed lineages.
pub fn purge_stale_lineages<'state_lf, 'bank_config>(
    branches: Vec<Branch<'state_lf, 'bank_config>>,
    params: &NightAdvanceParams,
    lifecycle: &LifecycleConfig,
    now: LifecycleMark,
) -> StalePurge<'state_lf, 'bank_config> {
    let max_lifetime_nights = params.max_lineage_lifetime_nights;
    let hard_stale_nights = params.hard_stale_nights;
    let current_step = now.step;
    let mut purge = StalePurge {
        survivors: Vec::new(),
        archived: Vec::new(),
        trashed: Vec::new(),
    };

    // Both arms disabled: nothing can ever be stale.
    if max_lifetime_nights == 0 && hard_stale_nights.is_none_or(|n| n == 0) {
        purge.survivors = branches;
        return purge;
    }

    let n_before = branches.len();
    let by_lineage = group_in_first_seen_order(branches, |branch| branch.lineage_id);
    let mut n_lineages_purged = 0;

    for lineage_branches in by_lineage {
        let freshest_origin = lineage_branches
            .iter()
            .map(Branch::staleness_origin)
            .max()
            .unwrap_or(0);
        let age = current_step.saturating_sub(freshest_origin);

        let best_llr = lineage_branches
            .iter()
            .map(|b| b.cumulative_llr)
            .fold(f64::NEG_INFINITY, f64::max);

        let Some(reason) = stale_reason(
            age,
            best_llr,
            max_lifetime_nights,
            params.stale_llr_floor,
            hard_stale_nights,
        ) else {
            purge.survivors.extend(lineage_branches);
            continue;
        };

        n_lineages_purged += 1;
        if classify_lineage(&lineage_branches, lifecycle) == Some(LineageClass::Protected) {
            let protected: Vec<_> = lineage_branches
                .into_iter()
                .filter(|branch| classify_branch(branch, lifecycle) == LineageClass::Protected)
                .collect();
            purge.trashed.push(TrashedLineage {
                branch: take_best_branch(protected)
                    .expect("a protected lineage has a protected branch"),
                trashed_at: now,
                reason,
            });
            continue;
        }

        // Archive the lineage's best branch (see `best_branch`), so what gets
        // reported is the arc the engine itself judged most plausible.
        let best = take_best_branch(lineage_branches).expect("lineage groups are never empty");
        if let Some(entry) = archive_entry(&best, params.archive_min_real_updates, current_step) {
            purge.archived.push(entry);
        }
    }

    PruningEvent::StaleLineagePurgeSummary {
        n_before,
        n_after: purge.survivors.len(),
        n_lineages_purged,
        n_lineages_archived: purge.archived.len(),
        n_lineages_trashed: purge.trashed.len(),
    }
    .emit();

    purge
}

/// Turn a branch about to leave the live set into an [`ArchivedTrajectory`],
/// or `None` if its arc is too thin to be worth reporting.
///
/// The credibility test is on `n_real_updates` rather than `cumulative_llr`
/// because [`Branch::from_null`](super::Branch::from_null) leaves that counter
/// untouched: a lineage still sitting at `1` was seeded from a pair and never
/// confirmed by a later night, which is precisely the two-point noise tracklet
/// that should not reach the output. A long arc, by contrast, has been
/// corroborated across nights whatever its accumulated coasting penalty.
///
/// Also refuses an empty `track_ids` defensively — `designation()` panics on
/// one, and while a live branch always carries at least its founding pair,
/// this is the boundary where that history leaves the engine.
pub(crate) fn archive_entry(
    branch: &Branch<'_, '_>,
    archive_min_real_updates: usize,
    current_step: usize,
) -> Option<ArchivedTrajectory> {
    if branch.n_real_updates < archive_min_real_updates || branch.track_ids().is_empty() {
        return None;
    }

    // The MAP hypothesis is what keeps the closed arc propagatable — see
    // `ArchivedTrajectory::map_state`. No live hypothesis means nothing to
    // link against later, so the arc is not worth archiving.
    let best = branch.bank.best()?;

    Some(ArchivedTrajectory {
        designation: branch.designation(),
        lineage_id: branch.lineage_id,
        track_ids: branch.track_ids().to_vec(),
        cumulative_llr: branch.cumulative_llr,
        n_real_updates: branch.n_real_updates,
        last_real_update_step: branch.last_real_update_step,
        archived_at_step: current_step,
        map_state: best.kf.to_snapshot(),
        absolute_magnitude_estimate: branch.bank.absolute_magnitude_estimate(),
        absolute_magnitude_sample_count: branch.bank.absolute_magnitude_sample_count(),
    })
}

/// Group items by key, keeping groups in the order their key first appears
/// in `items` and each group's members in input order.
///
/// The pruning passes break `cumulative_llr` ties by position (stable sort
/// in [`cap_top_b_per_lineage`], first-wins in `best_by_cumulative_llr`),
/// and their output order is the next visit's input order. Iterating a
/// `HashMap` here would make both depend on the per-process random hash
/// seed, so two runs on the same data could keep different branches. The map
/// below is only ever used for lookup, never iterated, so the result is a
/// pure function of the input order.
///
/// # Arguments
/// * `items` – Items to group, in their canonical order.
/// * `key_of` – Grouping key of an item.
///
/// # Return
/// The non-empty groups, ordered by first appearance of their key.
fn group_in_first_seen_order<T, K, F>(items: Vec<T>, key_of: F) -> Vec<Vec<T>>
where
    K: Hash + Eq,
    F: Fn(&T) -> K,
{
    let mut group_index: AHashMap<K, usize> = AHashMap::new();
    let mut groups: Vec<Vec<T>> = Vec::new();
    for item in items {
        let next_index = groups.len();
        let index = *group_index.entry(key_of(&item)).or_insert(next_index);
        if index == next_index {
            groups.push(Vec::new());
        }
        groups[index].push(item);
    }
    groups
}

/// Pick the branch with the highest `cumulative_llr` from a non-empty
/// group, the first on a tie: N-scan's own choice of a scan node's survivor
/// (a lineage's representative follows [`take_best_branch`] instead).
fn best_by_cumulative_llr<'state_lf, 'bank_config>(
    branches: Vec<Branch<'state_lf, 'bank_config>>,
) -> Branch<'state_lf, 'bank_config> {
    branches
        .into_iter()
        .reduce(|best, candidate| {
            if candidate.cumulative_llr > best.cumulative_llr {
                candidate
            } else {
                best
            }
        })
        .expect("groups are built from a non-empty input Vec<Branch>, never empty")
}

#[cfg(test)]
mod stale_lineage_tests {
    use super::stale_reason;
    use proptest::prelude::*;

    /// Whether [`stale_reason`] removes the lineage, by either test.
    fn lineage_is_stale(
        age: usize,
        best_llr: f64,
        max_lifetime_nights: usize,
        stale_llr_floor: f64,
        hard_stale_nights: Option<usize>,
    ) -> bool {
        stale_reason(
            age,
            best_llr,
            max_lifetime_nights,
            stale_llr_floor,
            hard_stale_nights,
        )
        .is_some()
    }

    // ── Unit truth table ──────────────────────────────────────────────────
    #[test]
    fn old_low_llr_is_stale() {
        assert!(lineage_is_stale(5, -1.0, 3, 0.0, None));
    }

    #[test]
    fn age_equal_to_budget_is_stale() {
        // boundary: age == max_lifetime counts as stale.
        assert!(lineage_is_stale(3, -1.0, 3, 0.0, None));
    }

    #[test]
    fn young_lineage_is_kept_regardless_of_llr() {
        assert!(!lineage_is_stale(2, -1e9, 3, 0.0, None));
    }

    #[test]
    fn high_llr_is_kept_even_when_old() {
        assert!(!lineage_is_stale(50, 1.0, 3, 0.0, None));
    }

    #[test]
    fn llr_exactly_at_floor_is_stale() {
        // `!(floor > floor)` == true, so a lineage sitting exactly on the
        // floor is purged (the `<=` boundary).
        assert!(lineage_is_stale(5, 0.0, 3, 0.0, None));
    }

    #[test]
    fn nan_llr_is_pruned_when_old() {
        // The whole point of `!(best_llr > floor)`: a NaN score (near-singular
        // covariance) must NOT escape the purge the way `NaN <= floor` would.
        assert!(lineage_is_stale(5, f64::NAN, 3, 0.0, None));
    }

    #[test]
    fn neg_inf_llr_is_pruned_when_old() {
        assert!(lineage_is_stale(5, f64::NEG_INFINITY, 3, 0.0, None));
    }

    #[test]
    fn pos_inf_llr_is_kept_when_old() {
        // +inf is over-confident but finite-evidence — keep it.
        assert!(!lineage_is_stale(5, f64::INFINITY, 3, 0.0, None));
    }

    #[test]
    fn disabled_budget_never_prunes() {
        assert!(!lineage_is_stale(1_000, f64::NEG_INFINITY, 0, 0.0, None));
        assert!(!lineage_is_stale(1_000, f64::NAN, 0, 0.0, None));
    }

    #[test]
    fn hard_cap_purges_regardless_of_llr() {
        // The scored arm would keep this lineage forever: its LLR is far above
        // the floor. That is precisely the case the hard cap exists for — a
        // confident-looking lineage that has not been confirmed in a long time
        // is still the one sweeping up other objects.
        assert!(!lineage_is_stale(50, 1_000.0, 3, 0.0, None));
        assert!(lineage_is_stale(50, 1_000.0, 3, 0.0, Some(10)));
    }

    #[test]
    fn hard_cap_respects_its_own_threshold() {
        assert!(!lineage_is_stale(9, 1_000.0, 0, 0.0, Some(10)));
        assert!(lineage_is_stale(10, 1_000.0, 0, 0.0, Some(10)));
    }

    #[test]
    fn zero_hard_cap_is_disabled_not_instant() {
        // `Some(0)` must not mean "purge everything the moment it exists":
        // reading it as a threshold would kill every lineage at age 0.
        assert!(!lineage_is_stale(0, 1_000.0, 0, 0.0, Some(0)));
        assert!(!lineage_is_stale(100, 1_000.0, 0, 0.0, Some(0)));
    }

    #[test]
    fn hard_cap_works_with_the_scored_arm_disabled() {
        // `max_lifetime_nights == 0` disables the scored arm entirely; the hard
        // cap must still apply on its own.
        assert!(lineage_is_stale(20, f64::INFINITY, 0, 0.0, Some(5)));
    }

    #[test]
    fn the_reason_names_the_test_that_fired() {
        use super::StaleReason;
        assert_eq!(stale_reason(2, -1.0, 3, 0.0, Some(10)), None);
        assert_eq!(
            stale_reason(5, -1.0, 3, 0.0, None),
            Some(StaleReason::LowLlr)
        );
        assert_eq!(
            stale_reason(10, 1_000.0, 3, 0.0, Some(10)),
            Some(StaleReason::HardAge)
        );
        // Both fire: the scored test is reported.
        assert_eq!(
            stale_reason(10, -1.0, 3, 0.0, Some(10)),
            Some(StaleReason::LowLlr)
        );
    }

    // ── Property-based ────────────────────────────────────────────────────
    proptest! {
        #[test]
        fn young_lineage_is_never_stale(
            age in 0usize..10_000,
            llr in proptest::num::f64::ANY,
            max in 1usize..10_000,
            floor in -1e6f64..1e6,
        ) {
            prop_assume!(age < max);
            prop_assert!(!lineage_is_stale(age, llr, max, floor, None));
        }

        #[test]
        fn disabled_is_never_stale(
            age in 0usize..10_000,
            llr in proptest::num::f64::ANY,
            floor in -1e6f64..1e6,
        ) {
            prop_assert!(!lineage_is_stale(age, llr, 0, floor, None));
        }

        #[test]
        fn staleness_is_monotone_in_age(
            age in 0usize..10_000,
            extra in 0usize..10_000,
            llr in proptest::num::f64::ANY,
            max in 1usize..10_000,
            floor in -1e6f64..1e6,
        ) {
            // Once stale, staying stale as the coasting age only grows.
            if lineage_is_stale(age, llr, max, floor, None) {
                prop_assert!(lineage_is_stale(age.saturating_add(extra), llr, max, floor, None));
            }
        }

        #[test]
        fn raising_finite_llr_never_makes_it_more_stale(
            age in 0usize..10_000,
            llr in -1e12f64..1e12,
            bump in 0.0f64..1e12,
            max in 1usize..10_000,
            floor in -1e6f64..1e6,
        ) {
            // A better-supported lineage can only become *less* prunable.
            if !lineage_is_stale(age, llr, max, floor, None) {
                prop_assert!(!lineage_is_stale(age, llr + bump, max, floor, None));
            }
        }

        #[test]
        fn non_finite_llr_pruned_when_old_except_pos_inf(
            max in 1usize..1_000,
            floor in -1e6f64..1e6,
            extra in 0usize..1_000,
        ) {
            let age = max + extra; // definitely old
            prop_assert!(lineage_is_stale(age, f64::NAN, max, floor, None));
            prop_assert!(lineage_is_stale(age, f64::NEG_INFINITY, max, floor, None));
            prop_assert!(!lineage_is_stale(age, f64::INFINITY, max, floor, None));
        }
    }
}

#[cfg(test)]
mod grouping_tests {
    use super::group_in_first_seen_order;

    #[test]
    fn groups_follow_first_appearance_and_keep_member_order() {
        let items = vec![(7, 'a'), (3, 'b'), (7, 'c'), (9, 'd'), (3, 'e'), (7, 'f')];
        let groups = group_in_first_seen_order(items, |&(key, _)| key);
        assert_eq!(
            groups,
            vec![
                vec![(7, 'a'), (7, 'c'), (7, 'f')],
                vec![(3, 'b'), (3, 'e')],
                vec![(9, 'd')],
            ]
        );
    }

    #[test]
    fn empty_input_yields_no_groups() {
        let groups = group_in_first_seen_order(Vec::<(u64, u64)>::new(), |&(key, _)| key);
        assert!(groups.is_empty());
    }
}
