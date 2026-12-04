//! Pure computation of a night's delta: what changed between the trajectory
//! tables (as summarized by a [`DbBranchIndex`]) and the engine's live
//! branches. Applied by [`crate::night_sync`]; nothing here does I/O.
//!
//! # Why the delta is small and complete
//!
//! A `branch_id` is never reused, and the engine never rewrites a live
//! branch in place except for its two N-scan anchor fields:
//!
//! * a lineage a visit could have touched is **replaced** by children with
//!   new ids — its extensions and its null (no detection) branch — and the
//!   parent disappears;
//! * a lineage out of every visit's reach is carried over untouched, ids
//!   included;
//! * every write on a bank (step, weight normalization, cap, prune, merge)
//!   happens on the copy that becomes a child;
//! * `apply_n_scan_pruning` re-anchors the surviving branch of a group in
//!   place: `ancestor_at_scan_horizon` and `ancestor_creation_step` are the
//!   only fields of a kept `branch_id` that change.
//!
//! So a night's change is exactly {branches created, branches removed,
//! anchors moved}, proportional to the lineages the night touched rather
//! than to the size of the tables. A mutation the engine might add later
//! outside these two fields would escape the delta: the equivalence test
//! between a delta and a full rewrite (root `tests/stream_sql.rs`)
//! compares every column and would catch it.
//!
//! # Self-repairing
//!
//! The delta is computed against what the tables **hold**, read at the start
//! of every sync, never against what the previous sync is believed to have
//! written. Whatever the tables' history (a failed sync, a crash, a
//! `convert` from another snapshot), one delta brings their set of branches
//! and anchors to the engine's.

use std::collections::{HashMap, HashSet};

use fink_fat_engine::topocentric_kf::branching::Branch;

/// The two columns of `branches` the engine updates in place (see the
/// [module doc](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AncestorFields {
    /// `branches.ancestor_at_scan_horizon`.
    pub ancestor_at_scan_horizon: i64,
    /// `branches.ancestor_creation_step`.
    pub ancestor_creation_step: i64,
}

impl AncestorFields {
    /// The anchor fields of `branch`, as stored.
    pub fn of(branch: &Branch) -> Self {
        Self {
            ancestor_at_scan_horizon: branch.ancestor_at_scan_horizon as i64,
            ancestor_creation_step: branch.ancestor_creation_step as i64,
        }
    }
}

/// What the trajectory tables hold, as far as a delta needs it: every
/// `branch_id` of `branches` with its [`AncestorFields`]. A few tens of
/// bytes per branch, read in one scan of `branches`
/// ([`crate::night_sync::read_branch_index`]).
pub type DbBranchIndex = HashMap<i64, AncestorFields>;

/// The difference between the tables and the engine's branches (see
/// [`night_delta`]). Generic over the branch type only so the comparison can
/// be unit-tested without building Kalman banks; in production `T` is
/// [`Branch`].
#[derive(Debug)]
pub struct NightDelta<'c, T> {
    /// Branches of the engine absent from the tables, in the engine's order:
    /// their rows are built and inserted.
    pub created: Vec<&'c T>,
    /// `branch_id`s in the tables the engine no longer holds, ascending:
    /// their rows are deleted.
    pub removed: Vec<i64>,
    /// Branches in both whose [`AncestorFields`] differ, with the engine's
    /// values, ascending by `branch_id`: their `branches` row is updated.
    pub mutated: Vec<(i64, AncestorFields)>,
}

impl<T> NightDelta<'_, T> {
    /// Whether the tables already match the engine.
    pub fn is_empty(&self) -> bool {
        self.created.is_empty() && self.removed.is_empty() && self.mutated.is_empty()
    }
}

/// Compare the tables (`db`) with the engine's live `branches`.
///
/// # Arguments
///
/// * `db` — see [`DbBranchIndex`].
/// * `branches` — every branch the tables must hold: the engine's live
///   branches and its trashed lineages'
///   (`BranchCollection::published_branches`).
///
/// # Returns
///
/// The [`NightDelta`], see [`diff_branches`].
pub fn night_delta<'c, 's: 'c, 'b: 'c>(
    db: &DbBranchIndex,
    branches: impl IntoIterator<Item = &'c Branch<'s, 'b>>,
) -> NightDelta<'c, Branch<'s, 'b>> {
    diff_branches(db, branches, |branch| {
        (branch.branch_id as i64, AncestorFields::of(branch))
    })
}

/// The comparison behind [`night_delta`], for any branch type.
///
/// # Arguments
///
/// * `db` — see [`DbBranchIndex`].
/// * `branches` — the engine's branches.
/// * `key` — a branch's `branch_id` and [`AncestorFields`], as stored.
///
/// # Returns
///
/// The [`NightDelta`]. A `branch_id` present twice in `branches` (a corrupt
/// snapshot) is listed twice in `created` when absent from `db`; inserting
/// it then fails on the primary key, as a full load would.
pub fn diff_branches<'c, T: 'c>(
    db: &DbBranchIndex,
    branches: impl IntoIterator<Item = &'c T>,
    key: impl Fn(&T) -> (i64, AncestorFields),
) -> NightDelta<'c, T> {
    let mut created = Vec::new();
    let mut mutated = Vec::new();
    let mut live = HashSet::with_capacity(db.len());
    for branch in branches {
        let (branch_id, fields) = key(branch);
        live.insert(branch_id);
        match db.get(&branch_id) {
            None => created.push(branch),
            Some(stored) if *stored != fields => mutated.push((branch_id, fields)),
            Some(_) => {}
        }
    }
    let mut removed: Vec<i64> = db
        .keys()
        .filter(|branch_id| !live.contains(branch_id))
        .copied()
        .collect();
    removed.sort_unstable();
    mutated.sort_unstable_by_key(|(branch_id, _)| *branch_id);
    NightDelta {
        created,
        removed,
        mutated,
    }
}

/// Number of distinct lineages among `branches` (recorded with every sync,
/// see [`crate::sync_state::SyncRecord`]).
pub fn lineage_count<'c, 's: 'c, 'b: 'c>(
    branches: impl IntoIterator<Item = &'c Branch<'s, 'b>>,
) -> usize {
    branches
        .into_iter()
        .map(|branch| branch.lineage_id)
        .collect::<HashSet<_>>()
        .len()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// A stand-in branch: `(branch_id, ancestor_at_scan_horizon,
    /// ancestor_creation_step)`.
    type Fake = (i64, i64, i64);

    fn fields(horizon: i64, step: i64) -> AncestorFields {
        AncestorFields {
            ancestor_at_scan_horizon: horizon,
            ancestor_creation_step: step,
        }
    }

    fn db(entries: &[Fake]) -> DbBranchIndex {
        entries
            .iter()
            .map(|&(id, horizon, step)| (id, fields(horizon, step)))
            .collect()
    }

    fn diff<'c>(db: &DbBranchIndex, branches: &'c [Fake]) -> NightDelta<'c, Fake> {
        diff_branches(db, branches, |&(id, horizon, step)| {
            (id, fields(horizon, step))
        })
    }

    fn created_ids(delta: &NightDelta<'_, Fake>) -> Vec<i64> {
        delta.created.iter().map(|branch| branch.0).collect()
    }

    /// A lineage no visit touched keeps its branches as they are.
    #[test]
    fn an_unchanged_lineage_gives_an_empty_delta() {
        let branches = [(1, 1, 0), (2, 1, 0)];
        let delta = diff(&db(&branches), &branches);
        assert!(delta.is_empty());
    }

    /// An extended lineage: the parent is replaced by its children (new ids,
    /// the null branch included).
    #[test]
    fn an_extension_removes_the_parent_and_creates_the_children() {
        let delta = diff(&db(&[(1, 1, 0)]), &[(5, 1, 0), (6, 1, 0)]);
        assert_eq!(created_ids(&delta), [5, 6]);
        assert_eq!(delta.removed, [1]);
        assert!(delta.mutated.is_empty());
    }

    /// N-scan pruning: the losers disappear, the survivor is re-anchored in
    /// place.
    #[test]
    fn n_scan_pruning_removes_the_losers_and_moves_the_survivors_anchor() {
        let delta = diff(&db(&[(5, 1, 0), (6, 1, 0), (7, 1, 0)]), &[(6, 6, 3)]);
        assert!(delta.created.is_empty());
        assert_eq!(delta.removed, [5, 7]);
        assert_eq!(delta.mutated, [(6, fields(6, 3))]);
    }

    /// A stale lineage purged (archived or dropped): all its branches go.
    #[test]
    fn a_purged_lineage_is_removed() {
        let delta = diff(&db(&[(1, 1, 0), (2, 2, 0)]), &[(2, 2, 0)]);
        assert_eq!(delta.removed, [1]);
        assert!(delta.created.is_empty() && delta.mutated.is_empty());
    }

    #[test]
    fn a_new_lineage_is_created() {
        let delta = diff(&db(&[(1, 1, 0)]), &[(1, 1, 0), (9, 9, 4)]);
        assert_eq!(created_ids(&delta), [9]);
        assert!(delta.removed.is_empty() && delta.mutated.is_empty());
    }

    #[test]
    fn empty_tables_get_every_branch() {
        let branches = [(3, 3, 0), (1, 1, 0), (2, 1, 0)];
        let delta = diff(&DbBranchIndex::new(), &branches);
        assert_eq!(created_ids(&delta), [3, 1, 2], "in the engine's order");
        assert!(delta.removed.is_empty() && delta.mutated.is_empty());
    }

    /// Tables ahead of (or unrelated to) the engine — a crash after a sync,
    /// a `convert` of another snapshot — are brought back to it.
    #[test]
    fn diverging_tables_are_repaired() {
        let delta = diff(
            &db(&[(1, 1, 0), (2, 1, 7), (30, 30, 0), (31, 30, 0)]),
            &[(1, 1, 0), (2, 1, 0), (4, 4, 2)],
        );
        assert_eq!(created_ids(&delta), [4]);
        assert_eq!(delta.removed, [30, 31]);
        assert_eq!(delta.mutated, [(2, fields(1, 0))]);
    }

    /// `tables` after `delta` is written to them, as
    /// `night_sync::apply_night_delta` does: removed rows deleted, created
    /// rows inserted, mutated anchors updated. Panics on a write the tables
    /// would refuse or ignore: deleting or updating an absent branch,
    /// inserting a present one.
    fn apply(mut tables: DbBranchIndex, delta: &NightDelta<'_, Fake>) -> DbBranchIndex {
        for branch_id in &delta.removed {
            assert!(
                tables.remove(branch_id).is_some(),
                "{branch_id} not in the tables"
            );
        }
        for &&(branch_id, horizon, step) in &delta.created {
            let previous = tables.insert(branch_id, fields(horizon, step));
            assert!(previous.is_none(), "{branch_id} already in the tables");
        }
        for &(branch_id, anchors) in &delta.mutated {
            let previous = tables.insert(branch_id, anchors);
            assert!(previous.is_some(), "{branch_id} not in the tables");
        }
        tables
    }

    /// Branches with distinct ids, in an arbitrary order. Ids and anchors
    /// come from small ranges, so that two draws share many ids, some with
    /// the same anchors and some not.
    fn branches() -> impl Strategy<Value = Vec<Fake>> {
        prop::collection::btree_map(0_i64..64, (0_i64..3, 0_i64..3), 0..40)
            .prop_map(|branches| {
                branches
                    .into_iter()
                    .map(|(branch_id, (horizon, step))| (branch_id, horizon, step))
                    .collect::<Vec<_>>()
            })
            .prop_shuffle()
    }

    proptest! {
        /// Whatever the tables hold, writing the delta to them gives exactly
        /// the engine's branches — the self-repair of the module doc — and
        /// the delta is listed as documented.
        #[test]
        fn writing_the_delta_gives_the_engines_branches(
            tables in branches(),
            engine in branches(),
        ) {
            let tables = db(&tables);
            let delta = diff(&tables, &engine);

            prop_assert_eq!(apply(tables.clone(), &delta), db(&engine));
            prop_assert_eq!(delta.is_empty(), tables == db(&engine));

            let absent: Vec<&Fake> = engine
                .iter()
                .filter(|(branch_id, ..)| !tables.contains_key(branch_id))
                .collect();
            prop_assert_eq!(&delta.created, &absent, "created: in the engine's order");
            prop_assert!(delta.removed.windows(2).all(|w| w[0] < w[1]), "removed: ascending");
            prop_assert!(
                delta.mutated.windows(2).all(|w| w[0].0 < w[1].0),
                "mutated: ascending"
            );
        }
    }
}
