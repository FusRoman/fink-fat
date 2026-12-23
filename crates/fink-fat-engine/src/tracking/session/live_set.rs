//! The session's live set: the live branches by lineage, the path the
//! pre-filter follows each one along, and the lineage index built from those
//! paths (see [`prefilter`](crate::tracking::prefilter)).

use photom::observation_dataset::observation::Observation;
use rayon::prelude::*;

use crate::{
    kalman::Observer,
    sky_index::healpix_binner::HealpixBinner,
    tracking::{
        Branch,
        association::VisitSettings,
        observer::VisitEphemeris,
        prefilter::{
            Coverage, NightLineageIndex, PrefilterPath, Window, index::slot_id, path_coverage,
            prefilter_path,
        },
        pruning::PrunableBranch,
    },
};

use super::{
    NightSession, OrchestrateEvent,
    slots::{LineageSlot, LineageSlots},
};

/// A live branch, with the path its coarse pre-filter follows it along over
/// the current window.
pub(super) struct LiveBranch {
    pub(super) branch: Branch,
    /// Set for every branch when a window opens, and for a branch spawned
    /// during a window right after its visit (see [`prefilter_path`]);
    /// `None` only in between.
    pub(super) path: Option<PrefilterPath>,
}

impl LiveBranch {
    /// `branch`, with no path yet.
    pub(super) fn new(branch: Branch) -> Self {
        Self { branch, path: None }
    }
}

impl PrunableBranch for LiveBranch {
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

/// Observer state at both ends of the current pre-filter window, `None`
/// when unresolved (the paths then fall back to a straight line, see
/// [`prefilter_path`]).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct WindowObservers {
    at_start: Option<Observer>,
    at_end: Option<Observer>,
}

impl NightSession {
    /// Make sure the lineage index covers `epoch` and every live lineage.
    ///
    /// When there is no index yet or `epoch` falls outside its window, open
    /// the window of the grid laid from `window_origin` that holds `epoch`:
    /// predict every branch's path over it (one prediction per branch, the
    /// start knot being carried over from the previous window when they
    /// touch) and build the index. Otherwise, index the lineages added since
    /// (reactivated by an admin command).
    ///
    /// The observer at the window's ends is the one of `representative`, an
    /// observation of the visit being processed.
    pub(super) fn refresh_index(
        &mut self,
        epoch: f64,
        window_origin: f64,
        ephemeris: &impl VisitEphemeris,
        representative: &Observation,
        settings: VisitSettings<'_>,
        binner: &HealpixBinner,
    ) {
        if let Some(index) = &self.index
            && index.window().contains(epoch)
        {
            let added: Vec<usize> = (index.n_slots()..self.slots.len()).collect();
            self.index_lineages(&added, settings, binner);
            return;
        }

        let window = Window::on_grid(window_origin, settings.params.prefilter_window_days, epoch);
        let observers = WindowObservers {
            at_start: ephemeris.observer(representative, window.start),
            at_end: ephemeris.observer(representative, window.end),
        };
        self.slots.par_rewrite_all(|members| {
            for member in members {
                let carried = member.path.as_ref().and_then(PrefilterPath::end_knot);
                member.path = Some(prefilter_path(
                    &member.branch,
                    window,
                    carried,
                    observers.at_start.as_ref(),
                    observers.at_end.as_ref(),
                    settings,
                ));
            }
        });
        let every_slot: Vec<usize> = (0..self.slots.len()).collect();
        let coverages = slot_coverages(&self.slots, &every_slot, window, settings, binner);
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
    pub(super) fn index_lineages(
        &mut self,
        which: &[usize],
        settings: VisitSettings<'_>,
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
                                observers.at_start.as_ref(),
                                observers.at_end.as_ref(),
                                settings,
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
        let coverages = slot_coverages(&self.slots, which, window, settings, binner);
        for (slot, coverage) in which.iter().zip(&coverages) {
            index.register(slot_id(*slot), coverage);
        }
    }
}

/// What the pre-filter of each slot of `which` may consult over `window`, in
/// the order of `which`: the union over the slot's branches of their
/// [`path_coverage`]. Computed in parallel.
fn slot_coverages(
    slots: &LineageSlots<LiveBranch>,
    which: &[usize],
    window: Window,
    settings: VisitSettings<'_>,
    binner: &HealpixBinner,
) -> Vec<Coverage> {
    let slots = slots.slots();
    which
        .par_iter()
        .map(|&index| slot_coverage(&slots[index], window, settings, binner))
        .collect()
}

/// What the pre-filter of one lineage may consult over `window`: the union
/// of its branches' coverages.
fn slot_coverage(
    slot: &LineageSlot<LiveBranch>,
    window: Window,
    settings: VisitSettings<'_>,
    binner: &HealpixBinner,
) -> Coverage {
    slot.members()
        .iter()
        .map(|live| {
            let path = live.path.as_ref().expect("every indexed branch has a path");
            path_coverage(
                path,
                window,
                settings.params.quick_reject_radius_rad,
                settings.params.prefilter_wide_radius_rad,
                binner,
            )
        })
        .reduce(Coverage::union)
        .expect("a slot is never empty")
}
