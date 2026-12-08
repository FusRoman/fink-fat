//! How much evidence a lineage holds: seed, young or protected.
//!
//! The engine decides it (`fink_fat_engine::topocentric_kf::branching::lifecycle`
//! classifies every lineage from its branches' evidence counters) and uses it
//! to decide what may happen to a stale lineage. The SQL writers store it in
//! `lineage_status.class`, which the explorer reads to show and filter it.

use serde::{Deserialize, Serialize};

/// How much evidence a lineage holds, which decides what the engine may do
/// with it once stale.
///
/// Ordered by evidence: `Seed < Young < Protected`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LineageClass {
    /// Never extended since its founding pair (`n_real_updates == 1`).
    Seed,
    /// Extended, but below the protection thresholds.
    Young,
    /// At or above both protection thresholds (real updates and nights).
    Protected,
}

impl LineageClass {
    /// Every variant, in the type's `Ord` order (least evidence first).
    pub const ALL: [LineageClass; 3] = [Self::Seed, Self::Young, Self::Protected];

    /// The class as stored in `lineage_status.class`.
    pub fn as_column(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Young => "young",
            Self::Protected => "protected",
        }
    }

    /// Parses `lineage_status.class`.
    ///
    /// # Arguments
    /// * `value` — the column value.
    ///
    /// # Return
    /// The class, or `None` for a value no fink-fat version writes.
    pub fn from_column(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|class| class.as_column() == value)
    }

    /// Position of the class in [`Self::ALL`], for per-class arrays.
    pub fn index(self) -> usize {
        self as usize
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Seed => "Seed",
            Self::Young => "Young",
            Self::Protected => "Protected",
        }
    }

    /// daisyUI badge color class, from least to most evidence.
    pub fn badge_class(self) -> &'static str {
        match self {
            Self::Seed => "badge-ghost",
            Self::Young => "badge-warning",
            Self::Protected => "badge-success",
        }
    }
}

impl std::fmt::Display for LineageClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_column_value_round_trips() {
        for class in LineageClass::ALL {
            assert_eq!(LineageClass::from_column(class.as_column()), Some(class));
        }
        assert_eq!(LineageClass::from_column("archived"), None);
    }

    #[test]
    fn all_follows_the_evidence_order_and_index() {
        assert!(LineageClass::ALL.is_sorted());
        for (i, class) in LineageClass::ALL.into_iter().enumerate() {
            assert_eq!(class.index(), i);
        }
    }
}
