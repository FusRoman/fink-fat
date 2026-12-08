//! The small pieces every lifecycle view shares: how a night, a trash
//! reason and a command are written, and the badges of a lineage's
//! lifecycle.

use dioxus::prelude::*;

use super::data::{AdminCommandView, CommandOutcome, Reactivation, StaleReason};
use super::requests::AdminAction;
use crate::nights::night_date;

/// When a command takes effect, the tooltip of every pending command and
/// the note of every action.
pub const PENDING_HELP: &str = "Applied by the tracker when the next night opens, shown here \
    once that night is synced (usually within a day or two; later if no night is observed).";

/// A night as a date, or a placeholder for a night without a name.
pub fn night_label(night: Option<i64>) -> String {
    night.map_or_else(
        || "an unnamed night".to_string(),
        |night| night_date(night).to_string(),
    )
}

/// The reason of a trashing, or a placeholder for one this version cannot
/// read.
pub fn reason_label(reason: Option<StaleReason>) -> &'static str {
    reason.map_or("unknown reason", StaleReason::label)
}

/// What a pending command will do, as a badge label.
pub fn pending_label(action: AdminAction) -> &'static str {
    match action {
        AdminAction::Delete => "Archive pending",
        AdminAction::Reactivate => "Reactivation pending",
    }
}

/// "Reactivated" badge, with the night of the last reactivation.
#[component]
pub fn ReactivatedBadge(reactivation: Reactivation) -> Element {
    rsx! {
        span {
            class: "badge badge-sm badge-info badge-outline",
            title: "Reactivated from the trash on {night_label(reactivation.night)}. It goes back to the trash if it stops receiving observations again.",
            "Reactivated"
        }
    }
}

/// "In the trash" badge.
#[component]
pub fn TrashedBadge() -> Element {
    rsx! {
        span {
            class: "badge badge-sm badge-error badge-outline",
            title: "Out of tracking: no longer extended by the tracker. Its data stay available.",
            "In the trash"
        }
    }
}

/// Badge of a pending command.
#[component]
pub fn PendingBadge(action: AdminAction) -> Element {
    rsx! {
        span {
            class: "badge badge-sm badge-warning",
            title: "{PENDING_HELP}",
            "{pending_label(action)}"
        }
    }
}

/// Badge of a command: its outcome, or pending.
#[component]
pub fn CommandStatusBadge(command: AdminCommandView) -> Element {
    match command.outcome {
        _ if command.is_pending() => rsx! {
            PendingBadge { action: command.action }
        },
        Some(outcome) => {
            let color = match outcome {
                CommandOutcome::Deleted => "badge-neutral",
                CommandOutcome::Reactivated => "badge-info",
                CommandOutcome::NotInTrash => "badge-ghost",
            };
            rsx! {
                span { class: "badge badge-sm {color}", "{outcome.label()}" }
            }
        }
        None => rsx! {
            span { class: "badge badge-sm badge-ghost", "Unknown outcome" }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_of_missing_values() {
        assert_eq!(night_label(None), "an unnamed night");
        assert_eq!(night_label(Some(51_544)), "2000-01-01");
        assert_eq!(reason_label(None), "unknown reason");
        assert_eq!(
            reason_label(Some(StaleReason::HardAge)),
            StaleReason::HardAge.label()
        );
    }
}
