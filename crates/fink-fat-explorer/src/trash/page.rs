//! The `/trash` route: the lineages the tracker moved out of tracking, for
//! everyone; on the admin instance, a selection to reactivate or archive
//! them, and the Commands tab.

use std::collections::{BTreeSet, HashMap};

use dioxus::prelude::*;

use super::badges::{night_label, reason_label, PendingBadge, ReactivatedBadge, PENDING_HELP};
use super::command_modal::CommandModal;
use super::commands::CommandsTab;
use super::data::{
    list_pending_commands, list_trashed_lineages, TrashCursor, TrashedLineage, TRASH_PAGE,
};
use super::requests::AdminAction;
use crate::homepage::lineage_class::ClassBadge;
use crate::nights::calendar_math::grouped_count;
use crate::Route;

/// What the page shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Trash,
    Commands,
}

/// What a visitor reads above the list.
const TRASH_EXPLANATION: &str = "A protected lineage (enough observations over enough nights) \
    that stops receiving observations is not deleted: the tracker moves it here. It is no longer \
    extended, but its page, observations and fits stay available. An admin can reactivate it \
    (tracking resumes) or archive it (it leaves the explorer).";

/// The `/trash` route.
#[component]
pub fn TrashPage() -> Element {
    let is_admin = crate::access::use_access_level().is_admin();
    let mut tab = use_signal(|| Tab::Trash);
    // Bumped when a command was queued: the list, the pending badges and
    // the Commands tab reload.
    let mut refresh_token = use_signal(|| 0_u64);

    // The Commands tab disappears if the access level turns out public.
    let shown = if is_admin { tab() } else { Tab::Trash };

    rsx! {
        div { class: "flex-1 bg-base-200 flex flex-col gap-4 p-4",
            div { class: "flex flex-wrap items-center justify-between gap-2",
                h1 { class: "text-xl font-semibold", "Trash" }
                if is_admin {
                    div { class: "tabs tabs-box tabs-sm",
                        button {
                            r#type: "button",
                            class: if shown == Tab::Trash { "tab tab-active" } else { "tab" },
                            onclick: move |_| tab.set(Tab::Trash),
                            "Lineages"
                        }
                        button {
                            r#type: "button",
                            class: if shown == Tab::Commands { "tab tab-active" } else { "tab" },
                            onclick: move |_| tab.set(Tab::Commands),
                            "Commands"
                        }
                    }
                }
            }
            match shown {
                Tab::Trash => rsx! {
                    TrashList {
                        is_admin,
                        refresh_token,
                        on_queued: move |_| refresh_token += 1,
                    }
                },
                Tab::Commands => rsx! {
                    CommandsTab { refresh_token }
                },
            }
        }
    }
}

/// The paginated list of the trash, with the admin selection.
#[component]
fn TrashList(is_admin: bool, refresh_token: Signal<u64>, on_queued: EventHandler<()>) -> Element {
    // Cursor of each page after the first.
    let mut cursors = use_signal(Vec::<TrashCursor>::new);
    let page = use_resource(move || async move {
        let _ = refresh_token();
        list_trashed_lineages(cursors().last().cloned(), TRASH_PAGE).await
    });
    // Admin only: the pending action of each lineage. Never fetched on the
    // public instance (the server would refuse anyway). Reactive on
    // `is_admin`: the access level arrives after the first render.
    let pending = use_resource(use_reactive!(|(is_admin,)| async move {
        let _ = refresh_token();
        if !is_admin {
            return HashMap::new();
        }
        list_pending_commands()
            .await
            .map(|commands| {
                commands
                    .into_iter()
                    .map(|command| (command.lineage_designation, command.action))
                    .collect::<HashMap<_, _>>()
            })
            .unwrap_or_default()
    }));
    let mut selection = use_signal(BTreeSet::<String>::new);
    let mut modal = use_signal(|| None::<AdminAction>);

    let pending_actions: HashMap<String, AdminAction> = pending.read().clone().unwrap_or_default();
    let n_selected = selection.read().len();

    rsx! {
        div { class: "card bg-base-100 shadow-sm",
            div { class: "card-body gap-3",
                p { class: "text-sm opacity-80", "{TRASH_EXPLANATION}" }
                match &*page.read() {
                    None => rsx! {
                        div { class: "flex justify-center py-6",
                            span { class: "loading loading-spinner" }
                        }
                    },
                    Some(Err(e)) => rsx! {
                        div { class: "alert alert-error text-sm", "{e}" }
                    },
                    Some(Ok(page)) if page.lineages.is_empty() => rsx! {
                        p { class: "text-sm opacity-60 py-6 text-center", "The trash is empty." }
                    },
                    Some(Ok(page)) => {
                        let page_index = cursors.read().len();
                        let first_row = page_index as i64 * TRASH_PAGE + 1;
                        let last_row = first_row + page.lineages.len() as i64 - 1;
                        let next = page.next.clone();
                        // Selectable rows of this page: no pending command.
                        let selectable: Vec<String> = page
                            .lineages
                            .iter()
                            .map(|lineage| lineage.lineage_designation.clone())
                            .filter(|designation| !pending_actions.contains_key(designation))
                            .collect();
                        let all_selected = !selectable.is_empty()
                            && selectable.iter().all(|d| selection.read().contains(d));
                        rsx! {
                            div { class: "overflow-x-auto",
                                table { class: "table table-sm",
                                    thead {
                                        tr {
                                            if is_admin {
                                                th {
                                                    input {
                                                        r#type: "checkbox",
                                                        class: "checkbox checkbox-sm",
                                                        title: "Select this page",
                                                        disabled: selectable.is_empty(),
                                                        checked: all_selected,
                                                        onchange: move |_| {
                                                            let mut selected = selection.write();
                                                            if all_selected {
                                                                for designation in &selectable {
                                                                    selected.remove(designation);
                                                                }
                                                            } else {
                                                                selected.extend(selectable.iter().cloned());
                                                            }
                                                        },
                                                    }
                                                }
                                            }
                                            th { "Lineage" }
                                            th { "Class" }
                                            th { "In the trash since" }
                                            th { "Reason" }
                                            th { class: "text-right", "LLR" }
                                            th { class: "text-right", "Updates" }
                                            th { class: "text-right", "Nights" }
                                            th { class: "text-right", "Arc (days)" }
                                            th { class: "text-right", "Obs." }
                                            th {}
                                        }
                                    }
                                    tbody {
                                        for lineage in page.lineages.iter().cloned() {
                                            TrashRow {
                                                key: "{lineage.lineage_designation}",
                                                pending: pending_actions.get(&lineage.lineage_designation).copied(),
                                                selected: selection.read().contains(&lineage.lineage_designation),
                                                is_admin,
                                                on_toggle: move |designation: String| {
                                                    let mut selected = selection.write();
                                                    if !selected.remove(&designation) {
                                                        selected.insert(designation);
                                                    }
                                                },
                                                lineage,
                                            }
                                        }
                                    }
                                }
                            }
                            div { class: "flex items-center justify-between gap-2",
                                span { class: "text-xs opacity-60",
                                    "{first_row}–{last_row} of {grouped_count(page.total)}"
                                }
                                div { class: "join",
                                    button {
                                        r#type: "button",
                                        class: "join-item btn btn-xs",
                                        disabled: page_index == 0,
                                        onclick: move |_| {
                                            cursors.write().pop();
                                        },
                                        "‹ Previous"
                                    }
                                    button {
                                        r#type: "button",
                                        class: "join-item btn btn-xs",
                                        disabled: next.is_none(),
                                        onclick: move |_| {
                                            if let Some(cursor) = next.clone() {
                                                cursors.write().push(cursor);
                                            }
                                        },
                                        "Next ›"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if is_admin && n_selected > 0 {
            div { class: "sticky bottom-4 z-20 self-center",
                div { class: "flex flex-wrap items-center gap-2 bg-base-100 shadow-lg rounded-box border border-base-300 px-4 py-2",
                    span { class: "text-sm font-medium", "{n_selected} selected" }
                    button {
                        r#type: "button",
                        class: "btn btn-sm btn-success",
                        title: "{PENDING_HELP}",
                        onclick: move |_| modal.set(Some(AdminAction::Reactivate)),
                        "Reactivate"
                    }
                    button {
                        r#type: "button",
                        class: "btn btn-sm btn-error",
                        title: "{PENDING_HELP}",
                        onclick: move |_| modal.set(Some(AdminAction::Delete)),
                        "Archive permanently"
                    }
                    button {
                        r#type: "button",
                        class: "btn btn-sm btn-ghost",
                        onclick: move |_| selection.write().clear(),
                        "Clear"
                    }
                }
            }
        }

        if let Some(action) = modal() {
            if is_admin {
                CommandModal {
                    action,
                    designations: selection.read().iter().cloned().collect::<Vec<_>>(),
                    on_close: move |_| modal.set(None),
                    on_queued: move |_| {
                        selection.write().clear();
                        on_queued.call(());
                    },
                }
            }
        }
    }
}

/// One lineage of the trash.
#[component]
fn TrashRow(
    lineage: TrashedLineage,
    pending: Option<AdminAction>,
    selected: bool,
    is_admin: bool,
    on_toggle: EventHandler<String>,
) -> Element {
    let designation = lineage.lineage_designation.clone();
    rsx! {
        tr { class: if selected { "bg-base-200" } else { "" },
            if is_admin {
                td {
                    input {
                        r#type: "checkbox",
                        class: "checkbox checkbox-sm",
                        disabled: pending.is_some(),
                        title: if pending.is_some() { "A command on this lineage is already pending" } else { "Select" },
                        checked: selected,
                        onchange: move |_| on_toggle.call(designation.clone()),
                    }
                }
            }
            td {
                Link {
                    to: Route::LineagePage {
                        lineage_id: lineage.lineage_designation.clone(),
                    },
                    class: "link link-primary link-hover font-mono",
                    "{lineage.lineage_designation}"
                }
            }
            td {
                ClassBadge { class: lineage.class }
            }
            td { class: "whitespace-nowrap", "{night_label(lineage.trashed_at_night)}" }
            td { class: "text-sm", "{reason_label(lineage.reason)}" }
            match lineage.figures {
                Some(figures) => rsx! {
                    td { class: "text-right", "{figures.cumulative_llr:.2}" }
                    td { class: "text-right", "{figures.n_real_updates}" }
                    td { class: "text-right", "{figures.n_nights}" }
                    td { class: "text-right", "{figures.arc_length_days:.1}" }
                    td { class: "text-right", "{figures.n_observations}" }
                },
                None => rsx! {
                    td { class: "text-right opacity-50", colspan: "5", "—" }
                },
            }
            td {
                div { class: "flex flex-wrap gap-1",
                    if let Some(reactivation) = lineage.reactivation {
                        ReactivatedBadge { reactivation }
                    }
                    if let Some(action) = pending {
                        PendingBadge { action }
                    }
                }
            }
        }
    }
}
