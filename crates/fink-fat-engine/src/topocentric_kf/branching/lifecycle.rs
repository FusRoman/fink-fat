//! Lineage lifecycle: which lineages the engine may drop on its own, the
//! trash where it puts the others, and the admin commands that take a
//! lineage out of the trash.
//!
//! # Classes
//!
//! Every lineage falls in one [`LineageClass`] ([`classify`]):
//!
//! * [`LineageClass::Seed`] — never extended since its founding pair;
//! * [`LineageClass::Protected`] — enough evidence to be worth a human look
//!   (thresholds in [`LifecycleConfig`]);
//! * [`LineageClass::Young`] — everything in between.
//!
//! # The trash
//!
//! When [`purge_stale_lineages`](super::pruning::purge_stale_lineages) finds
//! a stale lineage, seeds and young lineages keep the automatic behavior:
//! archived when credible enough, discarded otherwise. A **protected**
//! lineage is instead moved to the trash as a [`TrashedLineage`]: it stops
//! being propagated, but keeps its whole bank, so tracking can resume where
//! it stopped. The trash is persisted with the collection and its branches
//! stay in the database's trajectory tables.
//!
//! Only an [`AdminCommand`] takes a lineage out of the trash
//! ([`NightSession::apply_admin_commands`](super::NightSession::apply_admin_commands)):
//!
//! * [`AdminAction::Delete`] — the lineage leaves the trash as an
//!   [`ArchivedTrajectory`](super::ArchivedTrajectory);
//! * [`AdminAction::Reactivate`] — the lineage goes back to the live
//!   branches, its staleness age counted from the reactivation (see
//!   [`Branch::staleness_origin`]). If it goes stale again, it goes back to
//!   the trash.
//!
//! # Exactly once
//!
//! Commands come from the database, which only records their outcome at the
//! next sync. Every applied command is kept in
//! [`BranchCollection::pending_command_outcomes`](super::BranchCollection::pending_command_outcomes),
//! persisted with the snapshot, until the database has recorded it; a
//! command already applied is never applied again (see
//! [`resolve_admin_commands`]).

use std::collections::HashSet;

use photom::NightId;

use crate::engine_config::lifecycle_config::LifecycleConfig;
use crate::topocentric_kf::branching::branch::{Branch, BranchSnapshot};
use crate::topocentric_kf::branching::branch_id::BranchId;
use crate::{
    engine_config::{kalman_context::KalmanContext, kf_bank_config::KFBankConfig},
    topocentric_kf::branching::pruning::StaleReason,
};

/// When a lifecycle event happened: the engine's night index, and the night
/// itself when the caller named it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct LifecycleMark {
    /// Night index (`current_step`) of the event.
    pub step: usize,
    /// The night of the event, as its raw `u32` ([`NightId`]); `None` when
    /// the night was advanced without a name.
    pub night_id: Option<u32>,
}

impl LifecycleMark {
    /// The mark of an event at night index `step` of night `night_id`.
    pub fn new(step: usize, night_id: Option<NightId>) -> Self {
        Self {
            step,
            night_id: night_id.map(u32::from),
        }
    }

    /// The night of the event, when known.
    pub fn night(&self) -> Option<NightId> {
        self.night_id.map(NightId)
    }
}

/// How much evidence a lineage holds, which decides what the engine may do
/// with it once stale (see the [module doc](self#classes)).
///
/// Ordered by evidence: `Seed < Young < Protected`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LineageClass {
    /// Never extended since its founding pair (`n_real_updates == 1`).
    Seed,
    /// Extended, but below the protection thresholds.
    Young,
    /// At or above both thresholds of [`LifecycleConfig`].
    Protected,
}

impl LineageClass {
    /// The class as stored in `lineage_status.class`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Young => "young",
            Self::Protected => "protected",
        }
    }
}

/// Class of a candidate history from its evidence counters.
///
/// # Arguments
/// * `n_real_updates` – Real observation updates, the founding pair
///   counting as one ([`Branch::n_real_updates`]).
/// * `n_nights` – Distinct nights with a real update, the founding night
///   included ([`Branch::n_nights`]).
/// * `config` – The protection thresholds.
pub fn classify(n_real_updates: usize, n_nights: usize, config: &LifecycleConfig) -> LineageClass {
    if n_real_updates <= 1 {
        LineageClass::Seed
    } else if n_real_updates >= config.protected_min_real_updates
        && n_nights >= config.protected_min_nights
    {
        LineageClass::Protected
    } else {
        LineageClass::Young
    }
}

/// [`classify`] applied to one branch.
pub fn classify_branch(branch: &Branch<'_, '_>, config: &LifecycleConfig) -> LineageClass {
    classify(branch.n_real_updates, branch.n_nights, config)
}

/// Class of a lineage: the highest class among its branches — the evidence
/// held by its best-supported candidate history.
///
/// # Returns
/// `None` for an empty slice.
pub fn classify_lineage(
    branches: &[Branch<'_, '_>],
    config: &LifecycleConfig,
) -> Option<LineageClass> {
    branches
        .iter()
        .map(|branch| classify_branch(branch, config))
        .max()
}

/// A protected lineage the engine judged stale: out of the live set, kept
/// whole until an admin deletes or reactivates it (see the
/// [module doc](self#the-trash)).
#[derive(Clone)]
pub struct TrashedLineage<'state_lf, 'bank_config> {
    /// The lineage's best protected branch at trashing time, bank included:
    /// a reactivation resumes tracking from it.
    pub branch: Branch<'state_lf, 'bank_config>,
    /// When the lineage was trashed.
    pub trashed_at: LifecycleMark,
    /// Why the engine judged it stale.
    pub reason: StaleReason,
}

/// Owned, borrow-free snapshot of a [`TrashedLineage`].
#[derive(Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct TrashedLineageSnapshot {
    /// See [`TrashedLineage::branch`].
    pub branch: BranchSnapshot,
    /// See [`TrashedLineage::trashed_at`].
    pub trashed_at: LifecycleMark,
    /// See [`TrashedLineage::reason`].
    pub reason: StaleReason,
}

impl<'state_lf, 'bank_config> TrashedLineage<'state_lf, 'bank_config> {
    /// Convert to an owned snapshot (see [`Branch::to_snapshot`]).
    pub fn to_snapshot(&self) -> TrashedLineageSnapshot {
        TrashedLineageSnapshot {
            branch: self.branch.to_snapshot(),
            trashed_at: self.trashed_at,
            reason: self.reason,
        }
    }

    /// Rebuild from a snapshot, reattaching the live context (see
    /// [`Branch::from_snapshot`]).
    pub fn from_snapshot(
        snapshot: TrashedLineageSnapshot,
        shared_ctx: &'state_lf KalmanContext,
        config: &'bank_config KFBankConfig,
    ) -> Self {
        Self {
            branch: Branch::from_snapshot(snapshot.branch, shared_ctx, config),
            trashed_at: snapshot.trashed_at,
            reason: snapshot.reason,
        }
    }

    /// Designation of the trashed lineage.
    pub fn lineage_designation(&self) -> &BranchId {
        &self.branch.lineage_designation
    }
}

/// What an admin asks for a trashed lineage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdminAction {
    /// Archive the lineage and drop it from the trash.
    Delete,
    /// Put the lineage back in the live set.
    Reactivate,
}

impl AdminAction {
    /// The action as stored in `lineage_admin_commands.action`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Delete => "delete",
            Self::Reactivate => "reactivate",
        }
    }

    /// The action stored as `text`, `None` when unknown.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "delete" => Some(Self::Delete),
            "reactivate" => Some(Self::Reactivate),
            _ => None,
        }
    }
}

/// One admin command, as queued in the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminCommand {
    /// Identifier of the command (`lineage_admin_commands.id`).
    pub id: i64,
    /// Lineage the command targets.
    pub lineage_designation: BranchId,
    /// What to do with it.
    pub action: AdminAction,
}

/// What applying an [`AdminCommand`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum CommandOutcome {
    /// The lineage left the trash for the archive.
    Deleted,
    /// The lineage left the trash for the live set.
    Reactivated,
    /// No trashed lineage has this designation (unknown, live, or already
    /// taken out by an earlier command): nothing done.
    NotInTrash,
}

impl CommandOutcome {
    /// The outcome as stored in `lineage_admin_commands.outcome`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deleted => "deleted",
            Self::Reactivated => "reactivated",
            Self::NotInTrash => "not_in_trash",
        }
    }
}

/// A command the engine applied, with its outcome, kept until the database
/// records it (see the [module doc](self#exactly-once)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct AppliedCommand {
    /// See [`AdminCommand::id`].
    pub command_id: i64,
    /// What applying it did.
    pub outcome: CommandOutcome,
    /// When it was applied.
    pub applied_at: LifecycleMark,
}

/// Decide the outcome of each command, in order, against the designations
/// in the trash. Pure: the caller moves the lineages.
///
/// A command whose id is in `already_applied` is skipped (not listed): it
/// was applied before and its outcome is waiting to be recorded. Each
/// command sees the trash as the earlier ones left it, so a second command
/// on the same lineage gets [`CommandOutcome::NotInTrash`].
///
/// # Arguments
/// * `commands` – The commands, in the order they were queued.
/// * `trash` – Designations of the trashed lineages.
/// * `already_applied` – Ids of the commands applied earlier.
///
/// # Returns
/// Each command not skipped, with its outcome, in input order.
pub fn resolve_admin_commands<'c>(
    commands: &'c [AdminCommand],
    trash: impl IntoIterator<Item = BranchId>,
    already_applied: &HashSet<i64>,
) -> Vec<(&'c AdminCommand, CommandOutcome)> {
    let mut in_trash: HashSet<BranchId> = trash.into_iter().collect();
    let mut seen = already_applied.clone();
    commands
        .iter()
        .filter(|command| seen.insert(command.id))
        .map(|command| {
            let outcome = if !in_trash.remove(&command.lineage_designation) {
                CommandOutcome::NotInTrash
            } else {
                match command.action {
                    AdminAction::Delete => CommandOutcome::Deleted,
                    AdminAction::Reactivate => CommandOutcome::Reactivated,
                }
            };
            (command, outcome)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> LifecycleConfig {
        LifecycleConfig::default()
    }

    fn designation(name: &str) -> BranchId {
        BranchId(name.to_string())
    }

    fn command(id: i64, name: &str, action: AdminAction) -> AdminCommand {
        AdminCommand {
            id,
            lineage_designation: designation(name),
            action,
        }
    }

    fn outcomes(resolved: &[(&AdminCommand, CommandOutcome)]) -> Vec<(i64, CommandOutcome)> {
        resolved
            .iter()
            .map(|(command, outcome)| (command.id, *outcome))
            .collect()
    }

    #[test]
    fn a_never_extended_lineage_is_a_seed() {
        assert_eq!(classify(1, 1, &config()), LineageClass::Seed);
        assert_eq!(classify(0, 0, &config()), LineageClass::Seed);
    }

    #[test]
    fn protection_needs_six_updates() {
        assert_eq!(classify(5, 3, &config()), LineageClass::Young);
        assert_eq!(classify(6, 3, &config()), LineageClass::Protected);
    }

    #[test]
    fn protection_needs_two_nights() {
        assert_eq!(classify(8, 1, &config()), LineageClass::Young);
        assert_eq!(classify(8, 2, &config()), LineageClass::Protected);
    }

    #[test]
    fn thresholds_come_from_the_config() {
        let strict = LifecycleConfig {
            protected_min_real_updates: 10,
            protected_min_nights: 4,
        };
        assert_eq!(classify(9, 5, &strict), LineageClass::Young);
        assert_eq!(classify(10, 3, &strict), LineageClass::Young);
        assert_eq!(classify(10, 4, &strict), LineageClass::Protected);
    }

    #[test]
    fn classes_are_ordered_by_evidence() {
        assert!(LineageClass::Seed < LineageClass::Young);
        assert!(LineageClass::Young < LineageClass::Protected);
    }

    #[test]
    fn delete_and_reactivate_take_a_trashed_lineage_out() {
        let commands = [
            command(1, "A", AdminAction::Delete),
            command(2, "B", AdminAction::Reactivate),
        ];
        let resolved = resolve_admin_commands(
            &commands,
            [designation("A"), designation("B")],
            &HashSet::new(),
        );
        assert_eq!(
            outcomes(&resolved),
            [
                (1, CommandOutcome::Deleted),
                (2, CommandOutcome::Reactivated)
            ]
        );
    }

    #[test]
    fn a_lineage_outside_the_trash_is_not_in_trash() {
        let commands = [command(1, "live", AdminAction::Delete)];
        let resolved = resolve_admin_commands(&commands, [designation("A")], &HashSet::new());
        assert_eq!(outcomes(&resolved), [(1, CommandOutcome::NotInTrash)]);
    }

    #[test]
    fn a_second_command_on_the_same_lineage_finds_it_gone() {
        let commands = [
            command(1, "A", AdminAction::Reactivate),
            command(2, "A", AdminAction::Delete),
            command(3, "A", AdminAction::Reactivate),
        ];
        let resolved = resolve_admin_commands(&commands, [designation("A")], &HashSet::new());
        assert_eq!(
            outcomes(&resolved),
            [
                (1, CommandOutcome::Reactivated),
                (2, CommandOutcome::NotInTrash),
                (3, CommandOutcome::NotInTrash),
            ]
        );
    }

    #[test]
    fn an_already_applied_command_is_skipped() {
        let commands = [
            command(1, "A", AdminAction::Delete),
            command(2, "B", AdminAction::Delete),
        ];
        let resolved = resolve_admin_commands(
            &commands,
            [designation("A"), designation("B")],
            &HashSet::from([1]),
        );
        assert_eq!(outcomes(&resolved), [(2, CommandOutcome::Deleted)]);
    }

    #[test]
    fn a_command_listed_twice_is_applied_once() {
        let commands = [
            command(1, "A", AdminAction::Delete),
            command(1, "A", AdminAction::Delete),
        ];
        let resolved = resolve_admin_commands(&commands, [designation("A")], &HashSet::new());
        assert_eq!(outcomes(&resolved), [(1, CommandOutcome::Deleted)]);
    }

    #[test]
    fn stored_names_round_trip() {
        for action in [AdminAction::Delete, AdminAction::Reactivate] {
            assert_eq!(AdminAction::parse(action.as_str()), Some(action));
        }
        assert_eq!(AdminAction::parse("purge"), None);
    }

    #[test]
    fn a_mark_keeps_its_night() {
        let mark = LifecycleMark::new(4, Some(NightId(60_100)));
        assert_eq!(mark.night(), Some(NightId(60_100)));
        assert_eq!(LifecycleMark::new(4, None).night(), None);
    }
}
