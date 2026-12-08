//! The lifecycle of a lineage on its page, a section of its identity card:
//! badges for everyone, the trash status while it is in the trash, the
//! notice of an archived lineage, and on the admin instance the actions and
//! the commands on it.

use dioxus::prelude::*;

use super::badges::{
    night_label, reason_label, PendingBadge, ReactivatedBadge, TrashedBadge, PENDING_HELP,
};
use super::command_modal::CommandModal;
use super::commands::CommandList;
use super::data::{list_lineage_commands, LineageLifecycle};
use super::requests::AdminAction;
use crate::homepage::lineage_class::ClassBadge;
use crate::Route;

/// Lifecycle section of a tracked or trashed lineage: badges, trash status
/// and admin actions, sized for the identity card. Renders nothing for an
/// archived or unknown one (see [`ArchivedLineageNotice`]).
///
/// # Props
/// * `lineage_designation` — the lineage.
/// * `lifecycle` — where it stands.
/// * `on_queued` — called once a command was queued, so the page reloads
///   its lifecycle.
#[component]
pub fn LifecyclePanel(
    lineage_designation: String,
    lifecycle: LineageLifecycle,
    on_queued: EventHandler<()>,
) -> Element {
    let is_admin = crate::access::use_access_level().is_admin();
    let mut refresh_token = use_signal(|| 0_u64);
    let commands_designation = lineage_designation.clone();
    // Admin only, reactive on the access level (it arrives after the first
    // render) and on the queued commands.
    let commands = use_resource(use_reactive!(
        |(is_admin, commands_designation)| async move {
            let _ = refresh_token();
            if is_admin {
                list_lineage_commands(commands_designation).await.ok()
            } else {
                None
            }
        }
    ));
    let mut modal = use_signal(|| None::<AdminAction>);

    let commands = commands.read().clone().flatten().unwrap_or_default();
    let pending = commands
        .iter()
        .find(|command| command.is_pending())
        .map(|command| command.action);

    let (class, trash, reactivation) = match lifecycle {
        LineageLifecycle::Tracked {
            class,
            reactivation,
        } => (class, None, reactivation),
        LineageLifecycle::Trashed {
            class,
            since_night,
            reason,
            reactivation,
        } => (class, Some((since_night, reason)), reactivation),
        LineageLifecycle::Archived { .. } | LineageLifecycle::Unknown => return rsx! {},
    };

    rsx! {
        div { class: "divider text-xs opacity-60 my-0", "Lifecycle" }

        div { class: "flex flex-col gap-3",
            div { class: "flex flex-wrap items-center gap-2",
                ClassBadge { class }
                if trash.is_some() {
                    TrashedBadge {}
                }
                if let Some(reactivation) = reactivation {
                    ReactivatedBadge { reactivation }
                }
                if let Some(action) = pending {
                    PendingBadge { action }
                }
            }

            if let Some((since_night, reason)) = trash {
                div { class: "rounded-box border-l-4 border-warning bg-warning/10 px-3 py-2 text-sm",
                    p { class: "font-medium", "In the trash since {night_label(since_night)}" }
                    p { class: "text-xs opacity-70",
                        "{reason_label(reason)}. The tracker no longer extends it; its observations and fits stay available."
                    }
                }

                if is_admin {
                    if pending.is_some() {
                        p { class: "text-xs opacity-60", "{PENDING_HELP}" }
                    } else {
                        div { class: "grid grid-cols-2 gap-2",
                            button {
                                r#type: "button",
                                class: "btn btn-sm btn-outline btn-success",
                                onclick: move |_| modal.set(Some(AdminAction::Reactivate)),
                                "Reactivate"
                            }
                            button {
                                r#type: "button",
                                class: "btn btn-sm btn-outline btn-error",
                                onclick: move |_| modal.set(Some(AdminAction::Delete)),
                                "Archive"
                            }
                        }
                    }
                }
            }

            if is_admin && !commands.is_empty() {
                details { class: "group text-sm",
                    summary { class: "cursor-pointer select-none text-xs opacity-70 hover:opacity-100",
                        "Admin commands ({commands.len()})"
                    }
                    div { class: "mt-2",
                        CommandList { commands: commands.clone() }
                    }
                }
            }
        }

        if let Some(action) = modal() {
            if is_admin {
                CommandModal {
                    action,
                    designations: vec![lineage_designation.clone()],
                    on_close: move |_| modal.set(None),
                    on_queued: move |_| {
                        refresh_token += 1;
                        on_queued.call(());
                    },
                }
            }
        }
    }
}

/// What the page of an archived lineage shows instead of its data.
#[component]
pub fn ArchivedLineageNotice(
    lineage_designation: String,
    command_id: i64,
    night: Option<i64>,
) -> Element {
    rsx! {
        div { class: "card bg-base-100 shadow-sm max-w-2xl",
            div { class: "card-body gap-3",
                h2 { class: "card-title", "Archived lineage" }
                p { class: "text-sm",
                    "Lineage "
                    span { class: "font-mono", "{lineage_designation}" }
                    " was in the trash and has been archived (command #{command_id}, applied when the night of {night_label(night)} opened). It is no longer tracked nor shown in the explorer."
                }
                Link {
                    to: Route::TrashPage {},
                    class: "btn btn-sm btn-ghost self-start",
                    "Go to the trash"
                }
            }
        }
    }
}
