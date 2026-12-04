//! The best branch of a lineage: the one definition shared by the engine
//! (which branch a stale lineage leaves in the archive or the trash), the
//! database (`lineage_overview.best_branch_id`, the explorer's and the ADES
//! export's queries) and the explorer's homepage.
//!
//! # Rule
//!
//! The best branch has the highest [`ranked_llr`] (`cumulative_llr` with a
//! non-finite value counted as `0`); among equal values, the lowest
//! `branch_id`. The order is total and deterministic: two branches never
//! tie.
//!
//! The SQL side applies the same rule with
//! `ORDER BY fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC`, the
//! function created by the `V5__night_tables.sql` migration.
//!
//! N-scan pruning keeps its own choice of the surviving branch of a scan
//! node (first branch on equal `cumulative_llr`, a NaN never chosen): it is a
//! tracking decision, not the choice of a lineage's representative.

use std::cmp::Ordering;

use crate::topocentric_kf::branching::branch::Branch;

/// `cumulative_llr` as ranked by the best-branch rule: unchanged when
/// finite, `0` otherwise (NaN or ±∞).
///
/// A non-finite LLR is a numerical failure, not evidence: mapping it to `0`
/// (no evidence either way) keeps it from winning — Postgres sorts NaN above
/// every number — without letting `-∞` sink a branch below every real one.
pub fn ranked_llr(cumulative_llr: f64) -> f64 {
    if cumulative_llr.is_finite() {
        cumulative_llr
    } else {
        0.0
    }
}

/// Order of two branches, given as `(cumulative_llr, branch_id)`, by the
/// best-branch rule: [`Ordering::Less`] when `a` is the better one.
///
/// Sorting with it puts the best branch first.
pub fn best_first(a: (f64, u64), b: (f64, u64)) -> Ordering {
    ranked_llr(b.0)
        .total_cmp(&ranked_llr(a.0))
        .then_with(|| a.1.cmp(&b.1))
}

/// Index of the best of `items`, each read as `(cumulative_llr, branch_id)`
/// through `key` (see the [module doc](self#rule)); `None` when `items` is
/// empty.
pub fn best_index<T>(items: &[T], key: impl Fn(&T) -> (f64, u64)) -> Option<usize> {
    (0..items.len()).min_by(|&a, &b| best_first(key(&items[a]), key(&items[b])))
}

/// The best of `branches` (see the [module doc](self#rule)), taken out of
/// the vector; `None` when it is empty.
pub fn take_best_branch<'s, 'b>(mut branches: Vec<Branch<'s, 'b>>) -> Option<Branch<'s, 'b>> {
    let best = best_index(&branches, |branch| {
        (branch.cumulative_llr, branch.branch_id)
    })?;
    Some(branches.swap_remove(best))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_finite_llr_ranks_as_zero() {
        assert_eq!(ranked_llr(-3.5), -3.5);
        assert_eq!(ranked_llr(f64::NAN), 0.0);
        assert_eq!(ranked_llr(f64::INFINITY), 0.0);
        assert_eq!(ranked_llr(f64::NEG_INFINITY), 0.0);
    }

    #[test]
    fn the_highest_llr_wins_then_the_lowest_branch_id() {
        let items = [(1.0, 7), (4.0, 9), (4.0, 3), (2.0, 1)];
        assert_eq!(best_index(&items, |&item| item), Some(2));
        assert_eq!(best_index::<(f64, u64)>(&[], |&item| item), None);
    }

    #[test]
    fn neither_nan_nor_minus_infinity_beat_a_positive_llr_but_both_beat_a_negative_one() {
        let items = [(f64::NAN, 1), (2.0, 5), (f64::NEG_INFINITY, 2)];
        assert_eq!(best_index(&items, |&item| item), Some(1));

        let items = [(-1.0, 1), (f64::NAN, 4), (f64::NEG_INFINITY, 2)];
        assert_eq!(
            best_index(&items, |&item| item),
            Some(2),
            "both rank as 0: the lowest branch_id wins"
        );
    }

    #[test]
    fn the_order_is_total() {
        let mut items = [(3.0, 2), (f64::NAN, 9), (3.0, 1), (-2.0, 4)];
        items.sort_by(|&a, &b| best_first(a, b));
        let ids: Vec<u64> = items.iter().map(|&(_, id)| id).collect();
        assert_eq!(ids, [1, 2, 9, 4]);
    }
}
