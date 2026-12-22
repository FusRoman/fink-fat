//! What happened during one night, for the database's per-night tables
//! (`night_summary`, `night_lineage_updates`).
//!
//! # Who fills what
//!
//! [`NightSession::close`](super::NightSession::close) builds the
//! [`NightReport`] of the night it closes — visits, lineages extended or
//! seeded, lineages trashed or reactivated — and leaves it in
//! [`BranchCollection::last_night_report`](super::BranchCollection::last_night_report).
//! The engine never sees the alerts a caller rejected before them, so the
//! report's [`AlertCounts`] are zero: a streaming caller sets them from its
//! own counters.
//!
//! # Exactly once
//!
//! A caller that publishes reports to a database moves each one into
//! [`BranchCollection::pending_night_reports`](super::BranchCollection::pending_night_reports),
//! persisted with the snapshot, and clears it once a sync wrote them —
//! the same scheme as the admin-command outcomes (see
//! [`lifecycle`](super::lifecycle#exactly-once)). A batch run that publishes
//! nothing leaves the pending list empty, so it never grows.

use std::collections::BTreeMap;

use photom::NightId;

use crate::topocentric_kf::branching::{branch::Branch, branch_id::BranchId};

/// Alerts received during a night, by fate. Filled by the caller that
/// ingests alerts (zero when the engine was fed observations directly).
///
/// Every received alert is counted in exactly one of the other fields, so
/// `n_received` is their sum.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct AlertCounts {
    /// Alerts received.
    pub n_received: u64,
    /// Alerts accepted into the night.
    pub n_accepted: u64,
    /// Alerts without a source object (known solar-system objects), out of
    /// scope.
    pub n_rejected_no_object: u64,
    /// Alerts failing a quality cut.
    pub n_rejected_cut: u64,
    /// Alerts that could not be converted into an observation.
    pub n_rejected_unconvertible: u64,
    /// Alerts already accepted earlier in the night.
    pub n_rejected_duplicate: u64,
    /// Alerts of a night already closed.
    pub n_late: u64,
}

/// One lineage with a real update during a night: extended by an
/// observation of the night, or seeded by the night's discovery.
#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct LineageNightUpdate {
    /// The lineage.
    pub lineage_id: u64,
    /// Its designation.
    pub lineage_designation: BranchId,
    /// `true` when the night's discovery seeded it, `false` when it existed
    /// before the night.
    pub is_new: bool,
}

/// What happened during one night (see the [module doc](self)).
#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct NightReport {
    /// The night, as its raw `u32` ([`NightId`]); `None` when it was
    /// advanced without a name (such a report cannot be published).
    pub night_id: Option<u32>,
    /// The engine's night index.
    pub step: usize,
    /// Visits fed to the night.
    pub n_visits: usize,
    /// Lineages extended or seeded, by ascending `lineage_id` (see
    /// [`lineage_night_updates`]).
    pub lineages: Vec<LineageNightUpdate>,
    /// Protected lineages moved to the trash at the night's close.
    pub n_trashed: usize,
    /// Trashed lineages reactivated by an admin command when the night
    /// opened.
    pub n_reactivated: usize,
    /// The night's alerts (see [`AlertCounts`]).
    pub alerts: AlertCounts,
}

impl NightReport {
    /// The night, when known.
    pub fn night(&self) -> Option<NightId> {
        self.night_id.map(NightId)
    }

    /// Lineages that existed before the night and were extended by it.
    pub fn n_lineages_updated(&self) -> usize {
        self.lineages.iter().filter(|update| !update.is_new).count()
    }

    /// Lineages seeded by the night's discovery.
    pub fn n_new_lineages(&self) -> usize {
        self.lineages.iter().filter(|update| update.is_new).count()
    }
}

/// The lineages of `branches` with a real update at night index `step`,
/// one entry per lineage, by ascending `lineage_id`.
///
/// A lineage is listed when one of its branches has
/// `last_real_update_step == step` — a branch extended by an observation of
/// the night, or a seed of the night (a seed's founding update is at the
/// night it was seeded). Branches carried over by a null update keep their
/// parent's step and do not count. Pure.
///
/// # Arguments
/// * `branches` – The live branches after the night's close (pruning,
///   purge and discovery done).
/// * `step` – The night index just closed.
/// * `first_new_lineage_id` – The lineage-id counter when the night opened:
///   a lineage with an id at or above it was seeded during the night
///   (`is_new`).
pub fn lineage_night_updates(
    branches: &[Branch<'_, '_>],
    step: usize,
    first_new_lineage_id: u64,
) -> Vec<LineageNightUpdate> {
    updates_of(
        branches.iter().map(|branch| BranchUpdate {
            lineage_id: branch.lineage_id,
            lineage_designation: &branch.lineage_designation,
            last_real_update_step: branch.last_real_update_step,
            n_real_updates: branch.n_real_updates,
        }),
        step,
        first_new_lineage_id,
    )
}

/// The fields of a branch [`lineage_night_updates`] reads.
struct BranchUpdate<'a> {
    lineage_id: u64,
    lineage_designation: &'a BranchId,
    last_real_update_step: usize,
    n_real_updates: usize,
}

/// [`lineage_night_updates`] over the fields it reads, so it can be tested
/// without building Kalman filters.
fn updates_of<'a>(
    branches: impl IntoIterator<Item = BranchUpdate<'a>>,
    step: usize,
    first_new_lineage_id: u64,
) -> Vec<LineageNightUpdate> {
    let mut updated: BTreeMap<u64, &BranchId> = BTreeMap::new();
    for branch in branches {
        if branch.last_real_update_step == step && branch.n_real_updates > 0 {
            updated
                .entry(branch.lineage_id)
                .or_insert(branch.lineage_designation);
        }
    }
    updated
        .into_iter()
        .map(|(lineage_id, designation)| LineageNightUpdate {
            lineage_id,
            lineage_designation: designation.clone(),
            is_new: lineage_id >= first_new_lineage_id,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(lineage_id: u64, is_new: bool) -> LineageNightUpdate {
        LineageNightUpdate {
            lineage_id,
            lineage_designation: BranchId(format!("L{lineage_id}")),
            is_new,
        }
    }

    #[test]
    fn only_lineages_with_a_real_update_tonight_are_listed_once_each() {
        let designations: Vec<BranchId> = (0..4).map(|i| BranchId(format!("L{i}"))).collect();
        // (lineage_id, last_real_update_step, n_real_updates)
        let branches = [
            (2, 5, 3), // extended tonight
            (2, 5, 3), // a sibling, extended too: one entry
            (1, 4, 7), // carried over by a null update
            (3, 5, 1), // seeded tonight
            (0, 5, 0), // never updated: not a real update
        ];
        let updates = updates_of(
            branches
                .iter()
                .map(|&(lineage_id, step, n_real_updates)| BranchUpdate {
                    lineage_id,
                    lineage_designation: &designations[lineage_id as usize],
                    last_real_update_step: step,
                    n_real_updates,
                }),
            5,
            3,
        );
        assert_eq!(
            updates,
            [
                LineageNightUpdate {
                    lineage_id: 2,
                    lineage_designation: BranchId("L2".into()),
                    is_new: false,
                },
                LineageNightUpdate {
                    lineage_id: 3,
                    lineage_designation: BranchId("L3".into()),
                    is_new: true,
                },
            ]
        );
    }

    #[test]
    fn a_report_splits_extended_and_seeded_lineages() {
        let report = NightReport {
            night_id: Some(60_000),
            step: 3,
            n_visits: 2,
            lineages: vec![update(1, false), update(4, false), update(9, true)],
            n_trashed: 0,
            n_reactivated: 0,
            alerts: AlertCounts::default(),
        };
        assert_eq!(report.n_lineages_updated(), 2);
        assert_eq!(report.n_new_lineages(), 1);
        assert_eq!(report.night(), Some(NightId(60_000)));
    }
}
