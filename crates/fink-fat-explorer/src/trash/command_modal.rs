//! The confirmation modal of an admin action on trashed lineages, shared by
//! the trash view and the lineage page: what will happen, an optional note,
//! and for an archive (irreversible) a typed confirmation. Mounted only on
//! the admin instance, and only while open.

use dioxus::prelude::*;

use super::badges::PENDING_HELP;
use super::data::enqueue_lineage_commands;
use super::requests::{
    validate_request, AdminAction, EnqueueOutcome, EnqueueReport, MAX_NOTE_CHARS,
};

/// What the action does, shown above the note.
fn consequence(action: AdminAction) -> &'static str {
    match action {
        AdminAction::Reactivate => {
            "The lineages go back to tracking. Their staleness age restarts from that night: one \
             that receives no new observation goes back to the trash."
        }
        AdminAction::Delete => {
            "The lineages are archived and removed from the explorer. This cannot be undone."
        }
    }
}

/// The text an admin types to confirm an archive: the number of lineages.
fn confirmation_word(n_lineages: usize) -> String {
    n_lineages.to_string()
}

/// Where the modal is.
#[derive(Clone, PartialEq)]
enum ModalState {
    /// Filling the form.
    Editing,
    /// Request sent.
    Sending,
    /// Queued (possibly partly); the report of every lineage.
    Done(EnqueueReport),
    /// Refused or failed.
    Failed(String),
}

/// The confirmation modal.
///
/// # Props
/// * `action` — what to queue.
/// * `designations` — the lineages to act on, as they are when the modal
///   opens: later changes of the prop are ignored, so the report still
///   names them once the caller cleared its selection.
/// * `on_close` — called when the modal closes.
/// * `on_queued` — called once a request went through (some commands may
///   have been skipped), so the caller refreshes what it shows.
#[component]
pub fn CommandModal(
    action: AdminAction,
    designations: Vec<String>,
    on_close: EventHandler<()>,
    on_queued: EventHandler<()>,
) -> Element {
    let designations = use_hook(|| designations.clone());
    let mut note = use_signal(String::new);
    let mut typed = use_signal(String::new);
    let mut state = use_signal(|| ModalState::Editing);

    let n_lineages = designations.len();
    let n_note_chars = note.read().chars().count();
    let confirmed =
        action != AdminAction::Delete || typed().trim() == confirmation_word(n_lineages);
    let commands: Vec<(String, AdminAction)> = designations
        .iter()
        .map(|designation| (designation.clone(), action))
        .collect();
    // The same check as the server's, so the button says why it is off.
    let invalid = validate_request(&commands, Some(&note.read()))
        .err()
        .map(|error| error.to_string());
    let can_send = confirmed && invalid.is_none() && state() == ModalState::Editing;

    let send = move |_| {
        let commands = commands.clone();
        let note = note();
        state.set(ModalState::Sending);
        spawn(async move {
            match enqueue_lineage_commands(commands, Some(note)).await {
                Ok(report) => {
                    state.set(ModalState::Done(report));
                    on_queued.call(());
                }
                Err(error) => state.set(ModalState::Failed(error.to_string())),
            }
        });
    };

    let (title, button_class) = match action {
        AdminAction::Reactivate => ("Reactivate", "btn-success"),
        AdminAction::Delete => ("Archive permanently", "btn-error"),
    };
    let plural = if n_lineages == 1 { "" } else { "s" };

    rsx! {
        div {
            class: "fixed inset-0 z-50 bg-black/40",
            onclick: move |_| on_close.call(()),
        }
        div { class: "fixed inset-0 z-50 flex items-center justify-center p-4",
            div {
                class: "card bg-base-100 shadow-xl w-full max-w-lg max-h-[90vh] overflow-y-auto",
                onclick: move |evt| evt.stop_propagation(),
                div { class: "card-body gap-3",
                    div { class: "flex items-center justify-between",
                        h3 { class: "font-semibold", "{title}: {n_lineages} lineage{plural}" }
                        button {
                            class: "btn btn-sm btn-circle btn-ghost",
                            r#type: "button",
                            onclick: move |_| on_close.call(()),
                            "✕"
                        }
                    }

                    ul { class: "font-mono text-xs bg-base-200 rounded-box p-2 max-h-32 overflow-y-auto",
                        for designation in designations.iter() {
                            li { key: "{designation}", "{designation}" }
                        }
                    }

                    match state() {
                        ModalState::Editing | ModalState::Sending => rsx! {
                            p { class: "text-sm", "{consequence(action)}" }
                            p { class: "text-xs opacity-70", "{PENDING_HELP}" }

                            label { class: "flex flex-col gap-1",
                                span { class: "text-sm font-medium", "Note (optional)" }
                                textarea {
                                    class: "textarea textarea-bordered textarea-sm w-full",
                                    rows: "3",
                                    placeholder: "Why? Kept in the command history.",
                                    value: "{note}",
                                    oninput: move |evt| note.set(evt.value()),
                                }
                                span {
                                    class: if n_note_chars > MAX_NOTE_CHARS { "text-xs text-error self-end" } else { "text-xs opacity-60 self-end" },
                                    "{n_note_chars} / {MAX_NOTE_CHARS}"
                                }
                            }

                            if action == AdminAction::Delete {
                                label { class: "flex flex-col gap-1",
                                    span { class: "text-sm",
                                        "Type "
                                        span { class: "font-mono font-semibold", "{confirmation_word(n_lineages)}" }
                                        " (the number of lineages) to confirm."
                                    }
                                    input {
                                        class: "input input-bordered input-sm w-32",
                                        r#type: "text",
                                        inputmode: "numeric",
                                        value: "{typed}",
                                        oninput: move |evt| typed.set(evt.value()),
                                    }
                                }
                            }

                            if let Some(message) = &invalid {
                                div { class: "text-xs text-error", "{message}" }
                            }

                            div { class: "flex justify-end gap-2",
                                button {
                                    class: "btn btn-sm btn-ghost",
                                    r#type: "button",
                                    onclick: move |_| on_close.call(()),
                                    "Cancel"
                                }
                                button {
                                    class: "btn btn-sm {button_class}",
                                    r#type: "button",
                                    disabled: !can_send,
                                    onclick: send,
                                    if state() == ModalState::Sending {
                                        span { class: "loading loading-spinner loading-xs" }
                                    }
                                    "{title}"
                                }
                            }
                        },
                        ModalState::Done(report) => rsx! {
                            ReportSummary { report }
                            div { class: "flex justify-end",
                                button {
                                    class: "btn btn-sm",
                                    r#type: "button",
                                    onclick: move |_| on_close.call(()),
                                    "Close"
                                }
                            }
                        },
                        ModalState::Failed(message) => rsx! {
                            div { class: "alert alert-error text-sm", "{message}" }
                            div { class: "flex justify-end gap-2",
                                button {
                                    class: "btn btn-sm",
                                    r#type: "button",
                                    onclick: move |_| state.set(ModalState::Editing),
                                    "Back"
                                }
                            }
                        },
                    }
                }
            }
        }
    }
}

/// What became of each lineage of a request.
#[component]
fn ReportSummary(report: EnqueueReport) -> Element {
    let (n_queued, n_pending, n_absent) = report.counts();
    let already_pending = report
        .designations_with(EnqueueOutcome::AlreadyPending)
        .join(", ");
    let not_in_trash = report
        .designations_with(EnqueueOutcome::NotInTrash)
        .join(", ");
    rsx! {
        div { class: "flex flex-col gap-2 text-sm",
            if n_queued > 0 {
                div { class: "alert alert-success py-2",
                    "{n_queued} command(s) queued. {PENDING_HELP}"
                }
            }
            if n_pending > 0 {
                div { class: "alert alert-warning py-2 flex-col items-start",
                    span { "{n_pending} lineage(s) skipped: a command on them is already pending." }
                    span { class: "font-mono text-xs", "{already_pending}" }
                }
            }
            if n_absent > 0 {
                div { class: "alert py-2 flex-col items-start",
                    span { "{n_absent} lineage(s) skipped: no longer in the trash." }
                    span { class: "font-mono text-xs", "{not_in_trash}" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_confirmation_word_is_the_count() {
        assert_eq!(confirmation_word(1), "1");
        assert_eq!(confirmation_word(42), "42");
    }
}
