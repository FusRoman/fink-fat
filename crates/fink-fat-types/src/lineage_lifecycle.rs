//! The vocabulary of the lineage trash: why the engine trashed a lineage,
//! what an admin asks for a trashed lineage, and what applying that request
//! did.
//!
//! The engine decides and applies them
//! (`fink_fat_engine::topocentric_kf::branching::lifecycle`), the SQL writers
//! store them as text (`lineage_status.trash_reason`,
//! `lineage_admin_commands.action` and `.outcome`), and the explorer reads
//! them back to show the trash and queue commands. Each type has one text
//! form, used by every one of them.
//!
//! With the `rkyv` feature, the types also derive the `rkyv` traits: the
//! engine persists [`StaleReason`] and [`CommandOutcome`] in its snapshot.

use serde::{Deserialize, Serialize};

/// Which staleness test moved a lineage out of the live set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum StaleReason {
    /// Coasted at least `max_lineage_lifetime_nights` with its best
    /// `cumulative_llr` at or below `stale_llr_floor`.
    LowLlr,
    /// Coasted at least `hard_stale_nights`, whatever its LLR.
    HardAge,
}

impl StaleReason {
    /// Every variant.
    pub const ALL: [StaleReason; 2] = [Self::LowLlr, Self::HardAge];

    /// The reason as stored in `lineage_status.trash_reason`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LowLlr => "stale_low_llr",
            Self::HardAge => "stale_hard_age",
        }
    }

    /// Parses `lineage_status.trash_reason`.
    ///
    /// # Return
    /// The reason, or `None` for a value no fink-fat version writes.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|reason| reason.as_str() == text)
    }

    /// Human-readable explanation.
    pub fn label(self) -> &'static str {
        match self {
            Self::LowLlr => "Score too low for too long",
            Self::HardAge => "No observation for too long",
        }
    }
}

/// What an admin asks for a trashed lineage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdminAction {
    /// Archive the lineage and drop it from the trash.
    Delete,
    /// Put the lineage back in the live set.
    Reactivate,
}

impl AdminAction {
    /// Every variant.
    pub const ALL: [AdminAction; 2] = [Self::Delete, Self::Reactivate];

    /// The action as stored in `lineage_admin_commands.action`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Delete => "delete",
            Self::Reactivate => "reactivate",
        }
    }

    /// The action stored as `text`, `None` when unknown.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|action| action.as_str() == text)
    }

    /// Human-readable label (the verb of the action).
    pub fn label(self) -> &'static str {
        match self {
            Self::Delete => "Archive",
            Self::Reactivate => "Reactivate",
        }
    }
}

/// What applying an admin command did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum CommandOutcome {
    /// The lineage left the trash for the archive.
    Deleted,
    /// The lineage left the trash for the live set.
    Reactivated,
    /// No trashed lineage has this designation (unknown, live, or already
    /// taken out by an earlier command): nothing done.
    NotInTrash,
}

impl CommandOutcome {
    /// Every variant.
    pub const ALL: [CommandOutcome; 3] = [Self::Deleted, Self::Reactivated, Self::NotInTrash];

    /// The outcome as stored in `lineage_admin_commands.outcome`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deleted => "deleted",
            Self::Reactivated => "reactivated",
            Self::NotInTrash => "not_in_trash",
        }
    }

    /// Parses `lineage_admin_commands.outcome`.
    ///
    /// # Return
    /// The outcome, or `None` for a value no fink-fat version writes.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|outcome| outcome.as_str() == text)
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Deleted => "Archived",
            Self::Reactivated => "Reactivated",
            Self::NotInTrash => "Not in the trash",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_text_form_round_trips() {
        for reason in StaleReason::ALL {
            assert_eq!(StaleReason::parse(reason.as_str()), Some(reason));
        }
        for action in AdminAction::ALL {
            assert_eq!(AdminAction::parse(action.as_str()), Some(action));
        }
        for outcome in CommandOutcome::ALL {
            assert_eq!(CommandOutcome::parse(outcome.as_str()), Some(outcome));
        }
    }

    #[test]
    fn unknown_text_is_rejected() {
        assert_eq!(StaleReason::parse("stale"), None);
        assert_eq!(AdminAction::parse("restore"), None);
        assert_eq!(CommandOutcome::parse("pending"), None);
    }

    /// The text forms are the `CHECK` constraints of `lineage_status` and
    /// `lineage_admin_commands` (migration V4): changing one needs a
    /// migration.
    #[test]
    fn text_forms_match_the_database_constraints() {
        let reasons: Vec<_> = StaleReason::ALL.map(StaleReason::as_str).into();
        assert_eq!(reasons, ["stale_low_llr", "stale_hard_age"]);
        let actions: Vec<_> = AdminAction::ALL.map(AdminAction::as_str).into();
        assert_eq!(actions, ["delete", "reactivate"]);
        let outcomes: Vec<_> = CommandOutcome::ALL.map(CommandOutcome::as_str).into();
        assert_eq!(outcomes, ["deleted", "reactivated", "not_in_trash"]);
    }
}
