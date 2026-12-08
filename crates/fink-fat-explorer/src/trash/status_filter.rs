//! The status filter of the lineage table: every lineage, the tracked
//! ones, or those in the trash.

use serde::{Deserialize, Serialize};

/// Which lineages the table keeps by status.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StatusFilter {
    /// Every lineage.
    #[default]
    All,
    /// Only the lineages the tracker extends.
    Active,
    /// Only the lineages in the trash.
    Trashed,
}

impl StatusFilter {
    /// Every filter, in display order.
    pub const ALL: [StatusFilter; 3] = [Self::All, Self::Active, Self::Trashed];

    /// Whether the filter keeps a lineage.
    ///
    /// # Arguments
    /// * `trashed` — whether the lineage is in the trash.
    pub fn keeps(self, trashed: bool) -> bool {
        match self {
            Self::All => true,
            Self::Active => !trashed,
            Self::Trashed => trashed,
        }
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Active => "Active",
            Self::Trashed => "In the trash",
        }
    }

    /// Stable identifier, used as the value of a `select` option.
    pub fn key(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Active => "active",
            Self::Trashed => "trashed",
        }
    }

    /// The filter of [`Self::key`]; [`Self::All`] for anything else.
    pub fn from_key(key: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|filter| filter.key() == key)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_filter_keeps_its_lineages() {
        assert!(StatusFilter::All.keeps(true) && StatusFilter::All.keeps(false));
        assert!(StatusFilter::Active.keeps(false) && !StatusFilter::Active.keeps(true));
        assert!(StatusFilter::Trashed.keeps(true) && !StatusFilter::Trashed.keeps(false));
    }

    #[test]
    fn the_key_round_trips() {
        for filter in StatusFilter::ALL {
            assert_eq!(StatusFilter::from_key(filter.key()), filter);
        }
        assert_eq!(StatusFilter::from_key("archived"), StatusFilter::All);
    }
}
