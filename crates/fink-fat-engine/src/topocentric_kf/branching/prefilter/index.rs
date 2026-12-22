//! The cell → lineages index of the pre-filter over a time window.
//!
//! Lineages are identified by their slot index in the night's
//! [`LineageSlots`](super::super::lineage_slots::LineageSlots), which never
//! changes during the night. The index knows nothing else about them.
//!
//! # Registering again
//!
//! A lineage that branches at a visit gets new tracks, hence a new
//! [`Coverage`]: it is registered again. Rather than searching the cells of
//! its previous registration to remove it, each registration carries the
//! lineage's version, bumped at every registration; an entry whose version
//! is not the current one is simply skipped. The stale entries go away at the
//! next rebuild, one window later.

use ahash::AHashMap;

use crate::sky_index::spatial_binner::SpatialKey;
use crate::topocentric_kf::branching::prefilter::Coverage;

/// A closed time window `[start, end]` (MJD TT).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    /// First epoch of the window.
    pub start: f64,
    /// Last epoch of the window.
    pub end: f64,
}

impl Window {
    /// The window `[start, start + duration]`.
    ///
    /// # Arguments
    /// * `start` – First epoch (MJD TT).
    /// * `duration` – Length (days), non-negative.
    pub fn starting_at(start: f64, duration: f64) -> Self {
        debug_assert!(duration >= 0.0, "a window has a non-negative duration");
        Self {
            start,
            end: start + duration,
        }
    }

    /// The window holding `epoch` in the grid of windows of `duration` days
    /// laid end to end from `origin` (both ways); the window starting at
    /// `epoch` when the grid cannot be computed (non-finite input).
    ///
    /// Windows of one grid either coincide or only touch, so the end of one
    /// is the start of the next: a knot computed at the end of a window is
    /// reused at the start of the next.
    ///
    /// # Arguments
    /// * `origin` – Start of one window of the grid (MJD TT).
    /// * `duration` – Length of a window (days), strictly positive.
    /// * `epoch` – The epoch to hold (MJD TT).
    pub fn on_grid(origin: f64, duration: f64, epoch: f64) -> Self {
        let rank = ((epoch - origin) / duration).floor();
        let window = Self::starting_at(origin + rank * duration, duration);
        if rank.is_finite() && window.contains(epoch) {
            window
        } else {
            Self::starting_at(epoch, duration)
        }
    }

    /// Length of the window (days).
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }

    /// Whether `epoch` lies in the window, bounds included.
    pub fn contains(&self, epoch: f64) -> bool {
        (self.start..=self.end).contains(&epoch)
    }
}

/// One registration of a lineage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    slot: u32,
    version: u32,
}

/// Which lineages the pre-filter test may let through at a visit of the
/// window — see the [module doc](self) and the
/// [prefilter doc](super#the-index-finding-the-candidates-without-scanning-every-lineage).
#[derive(Debug, Clone)]
pub struct NightLineageIndex {
    window: Window,
    /// The lineages that may consult each cell.
    cells: AHashMap<SpatialKey, Vec<Entry>>,
    /// The lineages that are candidates at every visit
    /// ([`Coverage::Wide`]).
    wide: Vec<Entry>,
    /// Current version of each registered slot.
    versions: Vec<u32>,
}

impl NightLineageIndex {
    /// An empty index over `window`.
    pub fn new(window: Window) -> Self {
        Self {
            window,
            cells: AHashMap::new(),
            wide: Vec::new(),
            versions: Vec::new(),
        }
    }

    /// The index over `window` of the slots `0, 1, …` with the given
    /// coverages, in slot order.
    pub fn build(window: Window, coverages: impl IntoIterator<Item = Coverage>) -> Self {
        let mut index = Self::new(window);
        for (slot, coverage) in coverages.into_iter().enumerate() {
            index.register(slot_id(slot), &coverage);
        }
        index
    }

    /// The window the coverages were computed over.
    pub fn window(&self) -> Window {
        self.window
    }

    /// Number of slots registered: the slots `0..n_slots()`.
    pub fn n_slots(&self) -> usize {
        self.versions.len()
    }

    /// Number of slots whose current registration is [`Coverage::Wide`].
    pub fn n_wide(&self) -> usize {
        self.wide
            .iter()
            .filter(|entry| self.is_current(**entry))
            .count()
    }

    /// Register slot `slot` under `coverage`, replacing any earlier
    /// registration of it.
    ///
    /// # Arguments
    /// * `slot` – A slot already registered, or the next one
    ///   (`n_slots()`): slots are registered in order.
    /// * `coverage` – What its pre-filter test may consult over the window.
    ///
    /// # Panics
    /// When `slot` is beyond `n_slots()`.
    pub fn register(&mut self, slot: u32, coverage: &Coverage) {
        let index = slot as usize;
        assert!(
            index <= self.versions.len(),
            "slot {slot} registered before slot {}",
            self.versions.len()
        );
        if index == self.versions.len() {
            self.versions.push(0);
        } else {
            self.versions[index] += 1;
        }
        let entry = Entry {
            slot,
            version: self.versions[index],
        };
        match coverage {
            Coverage::Cells(cells) => {
                for &cell in cells {
                    self.cells.entry(cell).or_default().push(entry);
                }
            }
            Coverage::Wide => self.wide.push(entry),
        }
    }

    /// The slots whose pre-filter test may pass at a visit of the window
    /// whose alerts occupy `occupied`: every slot registered under one of
    /// those cells, and every wide slot.
    ///
    /// # Arguments
    /// * `occupied` – The cells holding at least one of the visit's alerts.
    /// * `out` – Receives the slots, sorted ascending, without duplicates
    ///   (cleared first).
    pub fn candidates(&self, occupied: impl IntoIterator<Item = SpatialKey>, out: &mut Vec<u32>) {
        out.clear();
        let current = |entry: &&Entry| self.is_current(**entry);
        for cell in occupied {
            if let Some(entries) = self.cells.get(&cell) {
                out.extend(entries.iter().filter(current).map(|entry| entry.slot));
            }
        }
        out.extend(self.wide.iter().filter(current).map(|entry| entry.slot));
        out.sort_unstable();
        out.dedup();
    }

    /// Whether `entry` is the slot's current registration.
    fn is_current(&self, entry: Entry) -> bool {
        self.versions[entry.slot as usize] == entry.version
    }
}

/// Slot index as stored by the index.
///
/// # Panics
/// Beyond `u32::MAX` slots — four billion live lineages.
pub fn slot_id(slot: usize) -> u32 {
    u32::try_from(slot).expect("fewer than 2^32 live lineages")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn cells(keys: &[u64]) -> Coverage {
        Coverage::Cells(keys.iter().copied().map(SpatialKey).collect())
    }

    fn candidates(index: &NightLineageIndex, occupied: &[u64]) -> Vec<u32> {
        let mut out = vec![99];
        index.candidates(occupied.iter().copied().map(SpatialKey), &mut out);
        out
    }

    #[test]
    fn the_window_includes_its_bounds() {
        let window = Window::starting_at(10.0, 0.5);
        assert!(window.contains(10.0) && window.contains(10.5) && window.contains(10.2));
        assert!(!window.contains(9.99) && !window.contains(10.51));
        assert_eq!(window.duration(), 0.5);
    }

    #[test]
    fn grid_windows_are_laid_end_to_end_from_the_origin() {
        let window = Window::on_grid(10.0, 0.25, 10.6);
        assert_eq!((window.start, window.end), (10.5, 10.75));
        let before = Window::on_grid(10.0, 0.25, 9.9);
        assert_eq!((before.start, before.end), (9.75, 10.0));
        let fallback = Window::on_grid(f64::NAN, 0.25, 3.0);
        assert_eq!(fallback.start, 3.0);
    }

    proptest! {
        #[test]
        fn a_grid_window_holds_its_epoch_and_touches_its_neighbors(
            origin in 60_000.0f64..61_000.0,
            duration in 0.01f64..1.0,
            offset in -5.0f64..5.0,
        ) {
            let window = Window::on_grid(origin, duration, origin + offset);
            prop_assert!(window.contains(origin + offset));
            let next = Window::on_grid(origin, duration, window.end + duration / 2.0);
            prop_assert!((next.start - window.end).abs() < 1e-9);
        }
    }

    #[test]
    fn an_empty_index_has_no_candidate() {
        let index = NightLineageIndex::new(Window::starting_at(0.0, 1.0));
        assert!(candidates(&index, &[1, 2, 3]).is_empty());
        assert_eq!(index.n_slots(), 0);
    }

    #[test]
    fn a_visit_finds_the_slots_of_its_cells_sorted_and_once() {
        let index = NightLineageIndex::build(
            Window::starting_at(0.0, 1.0),
            [cells(&[5, 6]), cells(&[7]), cells(&[6, 8]), Coverage::Wide],
        );
        assert_eq!(candidates(&index, &[6, 8]), [0, 2, 3]);
        assert_eq!(candidates(&index, &[7]), [1, 3]);
        assert_eq!(
            candidates(&index, &[42]),
            [3],
            "a wide slot is always a candidate"
        );
        assert_eq!(index.n_wide(), 1);
    }

    #[test]
    fn registering_again_replaces_the_previous_cells() {
        let mut index = NightLineageIndex::build(Window::starting_at(0.0, 1.0), [cells(&[1])]);
        index.register(0, &cells(&[2]));
        assert!(candidates(&index, &[1]).is_empty());
        assert_eq!(candidates(&index, &[2]), [0]);
        index.register(0, &Coverage::Wide);
        assert_eq!(index.n_wide(), 1);
        index.register(0, &cells(&[3]));
        assert_eq!(index.n_wide(), 0);
        assert!(candidates(&index, &[2]).is_empty());
    }

    #[test]
    fn a_new_slot_is_registered_after_the_others() {
        let mut index = NightLineageIndex::build(Window::starting_at(0.0, 1.0), [cells(&[1])]);
        index.register(1, &cells(&[1]));
        assert_eq!(candidates(&index, &[1]), [0, 1]);
        assert_eq!(index.n_slots(), 2);
    }

    #[test]
    #[should_panic(expected = "registered before")]
    fn skipping_a_slot_panics() {
        let mut index = NightLineageIndex::new(Window::starting_at(0.0, 1.0));
        index.register(1, &cells(&[1]));
    }

    fn any_coverage() -> impl Strategy<Value = Coverage> {
        prop_oneof![
            9 => prop::collection::vec(0u64..20, 0..5).prop_map(|keys| {
                let mut keys: Vec<_> = keys.into_iter().map(SpatialKey).collect();
                keys.sort_unstable();
                keys.dedup();
                Coverage::Cells(keys)
            }),
            1 => Just(Coverage::Wide),
        ]
    }

    proptest! {
        /// Registering again and again ends where a fresh build of the last
        /// registrations does.
        #[test]
        fn incremental_registration_matches_a_fresh_build(
            initial in prop::collection::vec(any_coverage(), 1..12),
            updates in prop::collection::vec((any::<prop::sample::Index>(), any_coverage()), 0..30),
            occupied in prop::collection::vec(0u64..20, 0..8),
        ) {
            let window = Window::starting_at(0.0, 1.0);
            let mut latest = initial.clone();
            let mut incremental = NightLineageIndex::build(window, initial);
            for (pick, coverage) in updates {
                let slot = pick.index(latest.len());
                incremental.register(slot_id(slot), &coverage);
                latest[slot] = coverage;
            }
            let fresh = NightLineageIndex::build(window, latest.clone());
            prop_assert_eq!(candidates(&incremental, &occupied), candidates(&fresh, &occupied));
            prop_assert_eq!(incremental.n_wide(), fresh.n_wide());

            // And the candidates are exactly the slots whose coverage meets
            // the visit, or is wide.
            let expected: Vec<u32> = latest.iter().enumerate().filter(|(_, coverage)| match coverage {
                Coverage::Wide => true,
                Coverage::Cells(keys) => keys.iter().any(|key| occupied.contains(&key.0)),
            }).map(|(slot, _)| slot_id(slot)).collect();
            prop_assert_eq!(candidates(&fresh, &occupied), expected);
        }
    }
}
