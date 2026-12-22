//! Stable per-lineage storage of a night's live branches.
//!
//! # Why
//!
//! A visit only ever changes the lineages whose filter met one of its alerts:
//! a few percent of the live set. Kept as one flat `Vec<Branch>`, the live
//! set would still be moved and regrouped whole at every visit (top-B cap
//! by lineage). [`LineageSlots`] stores the branches of each lineage
//! together, in a slot whose index never changes during the night, so a
//! visit rewrites only the slots it touches and leaves every other branch
//! where it is.
//!
//! # Order
//!
//! Slots follow the order in which their lineage first appears in the
//! branches the night starts from, and each slot keeps its members in input
//! order — the grouping the pruning passes use
//! (see [`pruning`](super::pruning)). Flattening the slots back
//! ([`LineageSlots::into_members`]) therefore gives back the input whenever
//! each lineage's branches were contiguous, which every pruning pass
//! guarantees.
//!
//! # Invariants
//!
//! * every slot is non-empty;
//! * every member of a slot belongs to the slot's lineage;
//! * no two slots hold the same lineage.
//!
//! They hold by construction ([`LineageSlots::from_members`]) and are
//! checked by `debug_assert` wherever a slot changes.
//!
//! The container is generic over its members so it can be tested on plain
//! values; the [`NightSession`](super::NightSession) stores branches with
//! their pre-filter anchor.

use rayon::prelude::*;

use crate::topocentric_kf::branching::pruning::group_in_first_seen_order;

/// The live branches of one lineage.
#[derive(Debug, Clone, PartialEq)]
pub struct LineageSlot<T> {
    lineage_id: u64,
    members: Vec<T>,
}

impl<T> LineageSlot<T> {
    /// Lineage every member belongs to.
    pub fn lineage_id(&self) -> u64 {
        self.lineage_id
    }

    /// The lineage's branches, never empty.
    pub fn members(&self) -> &[T] {
        &self.members
    }

    /// The lineage's branches, taken out of the slot.
    pub fn into_members(self) -> Vec<T> {
        self.members
    }
}

/// Per-lineage storage of a night's live branches — see the
/// [module doc](self).
#[derive(Debug, Clone, PartialEq)]
pub struct LineageSlots<T> {
    slots: Vec<LineageSlot<T>>,
    /// Members over every slot, kept up to date so that reading it costs
    /// nothing at every visit.
    n_members: usize,
}

impl<T> Default for LineageSlots<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            n_members: 0,
        }
    }
}

impl<T> LineageSlots<T> {
    /// Group `members` by lineage, in first-seen order (see the
    /// [module doc](self#order)).
    ///
    /// # Arguments
    /// * `members` – Live branches, in their canonical order.
    /// * `lineage_of` – Lineage of a member.
    pub fn from_members(
        members: impl IntoIterator<Item = T>,
        lineage_of: impl Fn(&T) -> u64,
    ) -> Self {
        let slots: Vec<LineageSlot<T>> = group_in_first_seen_order(members, &lineage_of)
            .into_iter()
            .map(|members| LineageSlot {
                lineage_id: lineage_of(&members[0]),
                members,
            })
            .collect();
        let n_members = slots.iter().map(|slot| slot.members.len()).sum();
        Self { slots, n_members }
    }

    /// Number of slots, i.e. of live lineages.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no lineage is live.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Number of members over every slot, i.e. of live branches.
    pub fn n_members(&self) -> usize {
        self.n_members
    }

    /// The slots, in order.
    pub fn slots(&self) -> &[LineageSlot<T>] {
        &self.slots
    }

    /// Every member, slot after slot.
    pub fn members(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().flat_map(|slot| slot.members.iter())
    }

    /// Add a lineage, in a new slot after the others.
    ///
    /// # Arguments
    /// * `lineage_id` – A lineage no slot holds yet.
    /// * `members` – Its branches, non-empty.
    pub fn push(&mut self, lineage_id: u64, members: Vec<T>) {
        debug_assert!(!members.is_empty(), "a slot is never empty");
        debug_assert!(
            self.slots.iter().all(|slot| slot.lineage_id != lineage_id),
            "lineage {lineage_id} already has a slot"
        );
        self.n_members += members.len();
        self.slots.push(LineageSlot {
            lineage_id,
            members,
        });
    }

    /// Replace the members of slot `index` by what `rewrite` makes of them.
    /// No other slot moves.
    ///
    /// # Arguments
    /// * `index` – Slot to rewrite.
    /// * `rewrite` – Takes the slot's members, returns its new ones
    ///   (non-empty, same lineage).
    ///
    /// # Panics
    /// When `index` is out of bounds.
    pub fn rewrite(&mut self, index: usize, rewrite: impl FnOnce(Vec<T>) -> Vec<T>) {
        let slot = &mut self.slots[index];
        let before = slot.members.len();
        slot.members = rewrite(std::mem::take(&mut slot.members));
        debug_assert!(!slot.members.is_empty(), "a slot is never empty");
        self.n_members = self.n_members - before + slot.members.len();
    }

    /// Flatten back to one list: every member, slot after slot.
    pub fn into_members(self) -> impl Iterator<Item = T> {
        self.slots.into_iter().flat_map(LineageSlot::into_members)
    }

    /// The slots, taken out of the container.
    pub fn into_slots(self) -> Vec<LineageSlot<T>> {
        self.slots
    }
}

impl<T: Send> LineageSlots<T> {
    /// Apply `rewrite` to the members of every slot, in parallel.
    ///
    /// # Arguments
    /// * `rewrite` – Changes one slot's members in place; leaves them
    ///   non-empty and of the same lineage.
    pub fn par_rewrite_all(&mut self, rewrite: impl Fn(&mut Vec<T>) + Sync + Send) {
        self.n_members = self
            .slots
            .par_iter_mut()
            .map(|slot| {
                rewrite(&mut slot.members);
                debug_assert!(!slot.members.is_empty(), "a slot is never empty");
                slot.members.len()
            })
            .sum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// `(lineage, tag)`: a member whose lineage is its first field.
    type Member = (u64, u32);

    fn lineage(member: &Member) -> u64 {
        member.0
    }

    fn slots_of(members: &[Member]) -> LineageSlots<Member> {
        LineageSlots::from_members(members.iter().copied(), lineage)
    }

    #[test]
    fn slots_follow_first_appearance_and_keep_member_order() {
        let slots = slots_of(&[(7, 0), (3, 1), (7, 2), (9, 3), (3, 4)]);
        let lineages: Vec<u64> = slots.slots().iter().map(LineageSlot::lineage_id).collect();
        assert_eq!(lineages, [7, 3, 9]);
        assert_eq!(slots.slots()[0].members(), [(7, 0), (7, 2)]);
        assert_eq!(slots.len(), 3);
        assert_eq!(slots.n_members(), 5);
    }

    #[test]
    fn an_empty_input_gives_no_slot() {
        let slots = slots_of(&[]);
        assert!(slots.is_empty());
        assert_eq!(slots.n_members(), 0);
        assert_eq!(slots.into_members().count(), 0);
    }

    #[test]
    fn a_pushed_lineage_comes_last() {
        let mut slots = slots_of(&[(1, 0)]);
        slots.push(5, vec![(5, 1), (5, 2)]);
        assert_eq!(slots.n_members(), 3);
        assert_eq!(
            slots.into_members().collect::<Vec<_>>(),
            [(1, 0), (5, 1), (5, 2)]
        );
    }

    #[test]
    fn rewriting_a_slot_updates_the_member_count() {
        let mut slots = slots_of(&[(1, 0), (2, 1)]);
        slots.rewrite(1, |mut members| {
            members.extend([(2, 2), (2, 3)]);
            members
        });
        assert_eq!(slots.n_members(), 4);
        slots.par_rewrite_all(|members| members.truncate(1));
        assert_eq!(slots.n_members(), 2);
        assert_eq!(slots.into_members().collect::<Vec<_>>(), [(1, 0), (2, 1)]);
    }

    /// Members whose lineages are stored contiguously, as every pruning pass
    /// leaves them.
    fn contiguous_members() -> impl Strategy<Value = Vec<Member>> {
        prop::collection::vec(1usize..4, 0..30).prop_map(|sizes| {
            let mut tag = 0;
            sizes
                .into_iter()
                .enumerate()
                .flat_map(|(lineage, size)| {
                    (0..size).map(move |_| lineage as u64).collect::<Vec<_>>()
                })
                .map(|lineage| {
                    tag += 1;
                    (lineage, tag)
                })
                .collect()
        })
    }

    proptest! {
        #[test]
        fn contiguous_lineages_round_trip_unchanged(members in contiguous_members()) {
            let round_trip: Vec<Member> = slots_of(&members).into_members().collect();
            prop_assert_eq!(round_trip, members);
        }

        #[test]
        fn any_input_round_trips_to_its_first_seen_grouping(
            members in prop::collection::vec((0u64..6, any::<u32>()), 0..40),
        ) {
            let expected: Vec<Member> = group_in_first_seen_order(members.iter().copied(), lineage)
                .into_iter()
                .flatten()
                .collect();
            let slots = slots_of(&members);
            prop_assert_eq!(slots.n_members(), members.len());
            prop_assert!(slots.slots().iter().all(|slot| !slot.members().is_empty()
                && slot.members().iter().all(|m| m.0 == slot.lineage_id())));
            prop_assert_eq!(slots.into_members().collect::<Vec<_>>(), expected);
        }

        #[test]
        fn rewriting_some_slots_leaves_the_others_untouched(
            members in contiguous_members(),
            picks in prop::collection::vec(any::<prop::sample::Index>(), 0..10),
        ) {
            let before = slots_of(&members);
            prop_assume!(!before.is_empty());
            let mut after = before.clone();
            let touched: std::collections::BTreeSet<usize> =
                picks.iter().map(|pick| pick.index(before.len())).collect();
            for &index in &touched {
                after.rewrite(index, |mut slot_members| {
                    slot_members.push((slot_members[0].0, u32::MAX));
                    slot_members
                });
            }
            prop_assert_eq!(after.n_members(), before.n_members() + touched.len());
            for (index, (old, new)) in before.slots().iter().zip(after.slots()).enumerate() {
                if touched.contains(&index) {
                    prop_assert_eq!(&new.members()[..old.members().len()], old.members());
                } else {
                    prop_assert_eq!(old, new);
                }
            }
        }
    }
}
