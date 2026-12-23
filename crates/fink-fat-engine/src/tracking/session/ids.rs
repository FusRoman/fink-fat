//! The id counters of a run: the only source of new branch and lineage ids.

use crate::tracking::Branch;

/// Next free `branch_id` / `lineage_id` — the only source of new ids during a
/// night, shared by the visit-level branching step and the end-of-night
/// discovery step so neither can hand out an id the other already used.
///
/// Two separate counters on purpose: `branch_id`s grow at every branching
/// event, `lineage_id`s only when discovery seeds a new lineage (see
/// [`seed_new_lineages`](crate::tracking::discovery::seed_new_lineages)).
///
/// Persisted with the collection (see
/// [`BranchCollection::ids`](crate::tracking::BranchCollection::ids)), so both counters are monotone across nights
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
    pub fn above_live_branches(branches: &[Branch]) -> Self {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
