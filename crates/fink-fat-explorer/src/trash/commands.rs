//! The Commands tab of the trash view (admin only): the pending commands,
//! then the history of the applied ones with their outcome; and the compact
//! list of one lineage's commands on its page.

use dioxus::prelude::*;

use super::badges::{night_label, CommandStatusBadge, PENDING_HELP};
use super::data::{
    list_command_history, list_pending_commands, AdminCommandView, COMMAND_HISTORY_PAGE,
};
use crate::Route;

/// The tab: pending commands, then the paginated history.
///
/// # Props
/// * `refresh_token` — bumped when a command was queued, to reload.
#[component]
pub fn CommandsTab(refresh_token: Signal<u64>) -> Element {
    let pending = use_resource(move || async move {
        let _ = refresh_token();
        list_pending_commands().await
    });
    // `before_id` of each page after the first.
    let mut cursors = use_signal(Vec::<i64>::new);
    let history = use_resource(move || async move {
        let _ = refresh_token();
        list_command_history(cursors().last().copied(), COMMAND_HISTORY_PAGE).await
    });

    rsx! {
        div { class: "flex flex-col gap-4",
            div { class: "card bg-base-100 shadow-sm",
                div { class: "card-body gap-2",
                    h2 { class: "card-title text-base", "Pending" }
                    p { class: "text-xs opacity-70", "{PENDING_HELP}" }
                    match &*pending.read() {
                        None => rsx! {
                            span { class: "loading loading-spinner loading-sm" }
                        },
                        Some(Err(e)) => rsx! {
                            div { class: "alert alert-error text-sm", "{e}" }
                        },
                        Some(Ok(commands)) if commands.is_empty() => rsx! {
                            p { class: "text-sm opacity-60", "No pending command." }
                        },
                        Some(Ok(commands)) => rsx! {
                            CommandsTable { commands: commands.clone() }
                        },
                    }
                }
            }

            div { class: "card bg-base-100 shadow-sm",
                div { class: "card-body gap-2",
                    h2 { class: "card-title text-base", "History" }
                    match &*history.read() {
                        None => rsx! {
                            span { class: "loading loading-spinner loading-sm" }
                        },
                        Some(Err(e)) => rsx! {
                            div { class: "alert alert-error text-sm", "{e}" }
                        },
                        Some(Ok(page)) if page.commands.is_empty() => rsx! {
                            p { class: "text-sm opacity-60", "No command applied yet." }
                        },
                        Some(Ok(page)) => {
                            let next_before = page.next_before;
                            let page_index = cursors.read().len();
                            rsx! {
                                CommandsTable { commands: page.commands.clone() }
                                div { class: "join self-end",
                                    button {
                                        r#type: "button",
                                        class: "join-item btn btn-xs",
                                        disabled: page_index == 0,
                                        onclick: move |_| {
                                            cursors.write().pop();
                                        },
                                        "‹ Newer"
                                    }
                                    button {
                                        r#type: "button",
                                        class: "join-item btn btn-xs",
                                        disabled: next_before.is_none(),
                                        onclick: move |_| {
                                            if let Some(before) = next_before {
                                                cursors.write().push(before);
                                            }
                                        },
                                        "Older ›"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A table of commands, pending or applied.
#[component]
fn CommandsTable(commands: Vec<AdminCommandView>) -> Element {
    rsx! {
        div { class: "overflow-x-auto",
            table { class: "table table-sm",
                thead {
                    tr {
                        th { "#" }
                        th { "Lineage" }
                        th { "Action" }
                        th { "Requested (UTC)" }
                        th { "Applied at night" }
                        th { "Status" }
                        th { "Note" }
                    }
                }
                tbody {
                    for command in commands {
                        tr { key: "{command.id}",
                            td { class: "opacity-60", "{command.id}" }
                            td {
                                Link {
                                    to: Route::LineagePage {
                                        lineage_id: command.lineage_designation.clone(),
                                    },
                                    class: "link link-primary link-hover font-mono",
                                    "{command.lineage_designation}"
                                }
                            }
                            td { "{command.action.label()}" }
                            td { class: "whitespace-nowrap", "{command.requested_at}" }
                            td { class: "whitespace-nowrap",
                                if command.is_pending() {
                                    "—"
                                } else {
                                    "{night_label(command.applied_at_night)}"
                                }
                            }
                            td {
                                CommandStatusBadge { command: command.clone() }
                            }
                            td { class: "text-xs max-w-xs whitespace-pre-wrap break-words",
                                "{command.note.clone().unwrap_or_default()}"
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The commands of one lineage, newest first, as a compact list that fits
/// a narrow card (the lineage is implied: no lineage column).
#[component]
pub fn CommandList(commands: Vec<AdminCommandView>) -> Element {
    rsx! {
        ul { class: "flex flex-col divide-y divide-base-300",
            for command in commands {
                li { key: "{command.id}", class: "flex flex-col gap-1 py-2 first:pt-0 last:pb-0",
                    div { class: "flex items-center justify-between gap-2",
                        span { class: "font-medium",
                            span { class: "opacity-50 mr-1", "#{command.id}" }
                            "{command.action.label()}"
                        }
                        CommandStatusBadge { command: command.clone() }
                    }
                    p { class: "text-xs opacity-60",
                        "Requested {command.requested_at} UTC"
                        if !command.is_pending() {
                            " · applied on the night of {night_label(command.applied_at_night)}"
                        }
                    }
                    if let Some(note) = command.note.clone() {
                        p { class: "text-xs italic whitespace-pre-wrap break-words", "{note}" }
                    }
                }
            }
        }
    }
}
