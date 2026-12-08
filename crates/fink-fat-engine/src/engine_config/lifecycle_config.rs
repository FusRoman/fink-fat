//! Lineage lifecycle thresholds: which lineages the engine may drop on its
//! own, and which it only moves to the trash (see
//! [`crate::topocentric_kf::branching::lifecycle`]).

use serde::{Deserialize, Serialize};

use crate::engine_config::{Validate, error::FieldError, validate_helpers::check_min_usize};

/// Thresholds of the lineage classes (see
/// [`LineageClass`](crate::topocentric_kf::branching::lifecycle::LineageClass)).
///
/// A lineage is **protected** once it has enough evidence to be worth a
/// human look: at least `protected_min_real_updates` real observations
/// **and** real observations on at least `protected_min_nights` distinct
/// nights. A protected lineage the engine judges stale is moved to the
/// trash instead of being archived or discarded, and only an admin command
/// takes it out (delete or reactivate). Seeds and young lineages keep the
/// automatic behavior of
/// [`purge_stale_lineages`](crate::topocentric_kf::branching::pruning::purge_stale_lineages).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LifecycleConfig {
    /// Minimum number of real (non-null) observation updates of a protected
    /// lineage, its founding pair counting as one
    /// ([`Branch::n_real_updates`](crate::topocentric_kf::branching::Branch::n_real_updates)).
    /// Must be `>= 2`: a lineage at `1` was never extended, it is a seed.
    pub protected_min_real_updates: usize,

    /// Minimum number of distinct nights with a real update of a protected
    /// lineage, its founding night included
    /// ([`Branch::n_nights`](crate::topocentric_kf::branching::Branch::n_nights)).
    /// Must be `>= 1`.
    pub protected_min_nights: usize,
}

impl Default for LifecycleConfig {
    /// Six real updates over at least two nights.
    fn default() -> Self {
        Self {
            protected_min_real_updates: 6,
            protected_min_nights: 2,
        }
    }
}

impl Validate for LifecycleConfig {
    /// `protected_min_real_updates >= 2` and `protected_min_nights >= 1`,
    /// every failure reported.
    fn validate(&self) -> Result<(), Vec<FieldError>> {
        let errors: Vec<FieldError> = [
            check_min_usize(
                "protected_min_real_updates",
                self.protected_min_real_updates,
                2,
                "set protected_min_real_updates to at least 2 (1 is a never-extended seed), e.g. 6",
            ),
            check_min_usize(
                "protected_min_nights",
                self.protected_min_nights,
                1,
                "set protected_min_nights to at least 1, e.g. 2",
            ),
        ]
        .into_iter()
        .flatten()
        .collect();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_valid() {
        assert!(LifecycleConfig::default().validate().is_ok());
    }

    #[test]
    fn every_bound_is_reported() {
        let errors = LifecycleConfig {
            protected_min_real_updates: 1,
            protected_min_nights: 0,
        }
        .validate()
        .unwrap_err();
        assert_eq!(errors.len(), 2);
    }
}
