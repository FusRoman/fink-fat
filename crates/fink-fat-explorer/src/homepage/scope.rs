//! Which part of the population the population views show: all of it, or
//! only the lineages the latest night touched ([`PopulationScope`]).
//!
//! The scope is chosen by the switch of
//! [`PopulationShell`](crate::homepage::PopulationShell) and applies to the
//! (a, e) plot, the 3D view and the lineage table alike, on top of the
//! legend's family, tier and class filters. Shared by the client and the
//! server: the in-RAM snapshot ([`crate::homepage::snapshot`]) encodes one
//! (a, e) payload per scope, and the listing and 3D server functions take
//! the scope as an argument.

use serde::{Deserialize, Serialize};

/// The part of the population the population views show.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PopulationScope {
    /// Every lineage of the trajectory tables.
    #[default]
    All,
    /// Only the lineages the latest night (the latest `night_summary` row)
    /// extended or seeded, as listed by its `night_lineage_updates` rows.
    LatestNight,
}

impl PopulationScope {
    /// Every scope, in [`PopulationScope::index`] order.
    pub const ALL: [PopulationScope; 2] = [PopulationScope::All, PopulationScope::LatestNight];

    /// Position of the scope in [`PopulationScope::ALL`], for per-scope
    /// arrays.
    pub fn index(self) -> usize {
        self as usize
    }

    /// The scope's segment in the (a, e) series URL (see
    /// [`crate::homepage::series_wire::population_series_path`]).
    pub fn as_path_segment(self) -> &'static str {
        match self {
            PopulationScope::All => "all",
            PopulationScope::LatestNight => "latest-night",
        }
    }

    /// The scope named by a URL segment, the inverse of
    /// [`PopulationScope::as_path_segment`].
    ///
    /// # Arguments
    /// * `segment` — the URL segment.
    ///
    /// # Return
    /// The scope, `None` for an unknown segment.
    pub fn from_path_segment(segment: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|scope| scope.as_path_segment() == segment)
    }

    /// Whether the scope keeps a lineage.
    ///
    /// # Arguments
    /// * `in_latest_night` — whether the latest night extended or seeded
    ///   the lineage.
    ///
    /// # Return
    /// `true` if the views show the lineage under this scope.
    pub fn keeps(self, in_latest_night: bool) -> bool {
        match self {
            PopulationScope::All => true,
            PopulationScope::LatestNight => in_latest_night,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_matches_the_position_in_all() {
        for (i, scope) in PopulationScope::ALL.into_iter().enumerate() {
            assert_eq!(scope.index(), i);
        }
    }

    #[test]
    fn path_segment_round_trips() {
        for scope in PopulationScope::ALL {
            assert_eq!(
                PopulationScope::from_path_segment(scope.as_path_segment()),
                Some(scope)
            );
        }
        assert_eq!(PopulationScope::from_path_segment("protected"), None);
    }

    #[test]
    fn only_the_latest_night_scope_filters() {
        assert!(PopulationScope::All.keeps(false));
        assert!(PopulationScope::All.keeps(true));
        assert!(!PopulationScope::LatestNight.keeps(false));
        assert!(PopulationScope::LatestNight.keeps(true));
    }
}
