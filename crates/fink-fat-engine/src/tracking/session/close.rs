//! Closing a night: per-lineage N-scan and stale purge, then discovery of
//! new lineages from the observations no surviving branch claimed, and the
//! night's report.

use std::collections::HashSet;

use photom::observation_dataset::{ObsId, observation::Observation};
use rayon::prelude::*;

use crate::{
    engine_config::{kalman_context::KalmanContext, main_config::EngineConfig},
    error::EngineError,
    seeding::SeedingContext,
    tracking::{
        Branch, BranchCollection,
        discovery::seed_new_lineages,
        lifecycle::LifecycleMark,
        night_report::{AlertCounts, NightReport, lineage_night_updates},
        pruning::{
            LineageFate, PruningEvent, StalePurge, n_scan_one_lineage, purge_one_lineage,
            stale_purge_enabled,
        },
    },
};

use super::{NightSession, OrchestrateEvent};

impl NightSession {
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
        kalman_context: &KalmanContext,
        seeding_context: &SeedingContext,
        engine_config: &EngineConfig,
    ) -> Result<BranchCollection, EngineError> {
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
        let pruned: Vec<(usize, LineageFate)> = self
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
        // *tried* tonight, but that didn't survive tonight's pruning (top-B
        // cap at each visit, N-scan and purge above), are not truly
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
}
