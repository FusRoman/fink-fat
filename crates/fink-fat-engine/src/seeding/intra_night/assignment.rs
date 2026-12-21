//! Sparse linear assignment with a no-link option.
//!
//! Rows are the detections of one exposure, columns the active tracks. Each
//! edge `(column, gain)` is a link the gates accept; a row may also stay
//! unassigned, for a gain of 0. [`solve`] returns the assignment of largest
//! total gain in which every column serves at most one row.
//!
//! # Algorithm
//!
//! Shortest augmenting paths with dual variables (Jonker & Volgenant 1987,
//! in the rectangular form of Crouse 2016), the cost of an edge being minus
//! its gain. Each row owns a private dummy column of cost 0, which stands
//! for "no link" and makes every problem feasible. The Dijkstra search of
//! each augmentation runs on a binary heap over the sparse edges, so a row
//! costs `O(E log E)` where `E` is the number of edges reached, instead of
//! the `O(n·m)` of the dense algorithm: an exposure has thousands of
//! detections but each one only a handful of candidate tracks.

use std::{cmp::Reverse, collections::BinaryHeap};

/// A heap key: `f64` under its total order.
#[derive(Clone, Copy, PartialEq)]
struct Key(f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// No row, or no column.
const NONE: usize = usize::MAX;

/// The assignment of largest total gain.
///
/// # Arguments
///
/// - `rows` — `rows[i]` lists the edges `(column, gain)` of row `i`;
///   columns are in `0..n_columns`, each at most once per row, gains finite.
/// - `n_columns` — the number of columns.
///
/// # Returns
///
/// The column of each row, `None` for a row left unassigned. No column is
/// used twice, and the sum of the gains of the chosen edges is the largest
/// possible. A row is left unassigned rather than given an edge of negative
/// gain.
pub fn solve(rows: &[Vec<(usize, f64)>], n_columns: usize) -> Vec<Option<usize>> {
    let n_rows = rows.len();
    // The dummy column of row `i` is `n_columns + i`.
    let total = n_columns + n_rows;
    let mut row_potential = vec![0.0; n_rows];
    let mut column_potential = vec![0.0; total];
    let mut column_of = vec![NONE; n_rows];
    let mut row_of = vec![NONE; total];
    let mut distance = vec![f64::INFINITY; total];
    let mut predecessor = vec![NONE; total];
    let mut settled = vec![false; total];
    let mut touched: Vec<usize> = Vec::new();
    let mut scanned: Vec<usize> = Vec::new();
    let mut heap = BinaryHeap::new();

    for start in 0..n_rows {
        heap.clear();
        let (mut row, mut reached) = (start, 0.0);
        let sink = loop {
            let edges = rows[row]
                .iter()
                .map(|&(column, gain)| (column, -gain))
                .chain([(n_columns + row, 0.0)]);
            for (column, cost) in edges {
                if settled[column] {
                    continue;
                }
                let reduced = reached + cost - row_potential[row] - column_potential[column];
                if reduced < distance[column] {
                    if distance[column].is_infinite() {
                        touched.push(column);
                    }
                    distance[column] = reduced;
                    predecessor[column] = row;
                    heap.push(Reverse((Key(reduced), column)));
                }
            }
            let column = loop {
                let Reverse((Key(d), column)) = heap
                    .pop()
                    .expect("the dummy column of the row is always reachable");
                if !settled[column] && d == distance[column] {
                    break column;
                }
            };
            reached = distance[column];
            if row_of[column] == NONE {
                break column;
            }
            settled[column] = true;
            scanned.push(column);
            row = row_of[column];
        };

        // Dual update, then augmentation along the predecessor chain.
        row_potential[start] += reached;
        for &column in &scanned {
            row_potential[row_of[column]] += reached - distance[column];
            column_potential[column] -= reached - distance[column];
        }
        let mut column = sink;
        loop {
            let row = predecessor[column];
            row_of[column] = row;
            let next = std::mem::replace(&mut column_of[row], column);
            if row == start {
                break;
            }
            column = next;
        }

        for column in touched.drain(..) {
            distance[column] = f64::INFINITY;
            settled[column] = false;
        }
        scanned.clear();
    }

    column_of
        .into_iter()
        .map(|column| (column < n_columns).then_some(column))
        .collect()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// The best total gain, by exhaustive search.
    fn brute_force(rows: &[Vec<(usize, f64)>], row: usize, used: &mut [bool]) -> f64 {
        if row == rows.len() {
            return 0.0;
        }
        let mut best = brute_force(rows, row + 1, used);
        for &(column, gain) in &rows[row] {
            if !used[column] {
                used[column] = true;
                best = best.max(gain + brute_force(rows, row + 1, used));
                used[column] = false;
            }
        }
        best
    }

    #[test]
    fn two_rows_share_out_two_columns() {
        // Row 0 prefers column 0, but row 1 can only take column 0: the
        // optimum gives column 1 to row 0.
        let rows = vec![vec![(0, 5.0), (1, 4.0)], vec![(0, 3.0)]];
        assert_eq!(solve(&rows, 2), vec![Some(1), Some(0)]);
    }

    #[test]
    fn negative_gains_are_left_unassigned() {
        let rows = vec![vec![(0, -1.0)], vec![]];
        assert_eq!(solve(&rows, 1), vec![None, None]);
        assert!(solve(&[], 3).is_empty());
    }

    /// Up to 6 rows and 6 columns, each edge present with probability ½,
    /// gains of both signs.
    fn problem() -> impl Strategy<Value = (Vec<Vec<(usize, f64)>>, usize)> {
        (1usize..=6, 1usize..=6).prop_flat_map(|(n_rows, n_columns)| {
            let row = prop::collection::vec(prop::option::weighted(0.5, -2.0..8.0f64), n_columns)
                .prop_map(|gains| {
                    gains
                        .into_iter()
                        .enumerate()
                        .filter_map(|(column, gain)| gain.map(|g| (column, g)))
                        .collect::<Vec<_>>()
                });
            (prop::collection::vec(row, n_rows), Just(n_columns))
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        /// The total gain is the exhaustive optimum, every chosen edge
        /// exists, and no column is used twice.
        #[test]
        fn prop_assignment_is_optimal((rows, n_columns) in problem()) {
            let solution = solve(&rows, n_columns);
            prop_assert_eq!(solution.len(), rows.len());
            let mut used = vec![false; n_columns];
            let mut gain = 0.0;
            for (row, column) in solution.iter().enumerate() {
                if let Some(column) = *column {
                    prop_assert!(!std::mem::replace(&mut used[column], true));
                    let edge = rows[row].iter().find(|e| e.0 == column);
                    prop_assert!(edge.is_some());
                    gain += edge.unwrap().1;
                }
            }
            let best = brute_force(&rows, 0, &mut vec![false; n_columns]);
            prop_assert!((gain - best).abs() < 1e-9, "{} vs {}", gain, best);
        }
    }
}
