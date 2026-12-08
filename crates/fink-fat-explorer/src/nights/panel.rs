//! The side panel of one night: its counters, then the lineages it
//! extended or seeded, a page at a time.

use dioxus::prelude::*;

use crate::nights::{
    calendar_math::grouped_count,
    data::{
        get_night_summary, list_night_lineages, LineageFate, NightLineage, NightSummary,
        NIGHT_LINEAGES_PAGE,
    },
    night_date,
};
use crate::Route;

/// Which lineages of the night the list shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineageFilter {
    /// Extended or seeded by the night.
    All,
    /// Seeded by the night.
    New,
}

/// The panel of one night.
///
/// # Props
/// * `night_id` — the night shown.
#[component]
pub fn NightPanel(night_id: i64) -> Element {
    let summary = use_resource(use_reactive!(|(night_id,)| get_night_summary(night_id)));
    let date = night_date(night_id);

    rsx! {
        div { class: "card bg-base-100 shadow-sm",
            div { class: "card-body gap-4 p-4 md:p-5",
                div { class: "flex items-baseline justify-between gap-2",
                    h2 { class: "card-title text-lg", "Night of {date}" }
                    span { class: "text-xs opacity-60 font-mono", "MJD {night_id}" }
                }
                match &*summary.read() {
                    None => rsx! {
                        div { class: "flex justify-center py-8",
                            span { class: "loading loading-spinner loading-md" }
                        }
                    },
                    Some(Err(e)) => rsx! {
                        div { class: "alert alert-error text-sm", "{e}" }
                    },
                    Some(Ok(None)) => rsx! {
                        div { class: "alert text-sm", "The streaming pipeline published no summary for this night." }
                    },
                    Some(Ok(Some(summary))) => rsx! {
                        NightCounters { summary: *summary }
                        NightLineageList { night_id, summary: *summary }
                    },
                }
            }
        }
    }
}

/// One figure of the counters grid.
#[component]
fn Counter(
    label: &'static str,
    value: i64,
    help: &'static str,
    accent: Option<&'static str>,
) -> Element {
    let value = grouped_count(value);
    let accent = accent.unwrap_or("");
    rsx! {
        div { class: "rounded-box bg-base-200 px-3 py-2", title: "{help}",
            div { class: "text-xs opacity-60", "{label}" }
            div { class: "text-lg font-semibold tabular-nums {accent}", "{value}" }
        }
    }
}

/// The alert and lineage counters of a night.
#[component]
fn NightCounters(summary: NightSummary) -> Element {
    let n_rejected = summary.n_rejected_no_object
        + summary.n_rejected_cut
        + summary.n_rejected_unconvertible
        + summary.n_rejected_duplicate;

    rsx! {
        div { class: "flex flex-col gap-2",
            h3 { class: "text-xs font-semibold uppercase tracking-wide opacity-60",
                "Alerts"
            }
            div { class: "grid grid-cols-2 sm:grid-cols-4 gap-2",
                Counter {
                    label: "Received",
                    value: summary.n_received,
                    help: "Alerts received while the night was open",
                    accent: "text-primary",
                }
                Counter {
                    label: "Accepted",
                    value: summary.n_accepted,
                    help: "Alerts accepted into the night",
                }
                Counter {
                    label: "Rejected",
                    value: n_rejected,
                    help: "Quality cuts, duplicates, alerts without a diaObject and unconvertible alerts",
                }
                Counter {
                    label: "Late",
                    value: summary.n_late,
                    help: "Alerts of a night already closed, received during this one",
                }
            }
            if n_rejected > 0 {
                p { class: "text-xs opacity-70",
                    "Rejected: {grouped_count(summary.n_rejected_cut)} by the quality cuts, "
                    "{grouped_count(summary.n_rejected_duplicate)} duplicates, "
                    "{grouped_count(summary.n_rejected_no_object)} without a diaObject, "
                    "{grouped_count(summary.n_rejected_unconvertible)} unconvertible."
                }
            }
            h3 { class: "text-xs font-semibold uppercase tracking-wide opacity-60 mt-1",
                "Tracking"
            }
            div { class: "grid grid-cols-2 sm:grid-cols-4 gap-2",
                Counter {
                    label: "Visits",
                    value: summary.n_visits,
                    help: "Visits the tracker advanced through during the night",
                }
                Counter {
                    label: "Updated",
                    value: summary.n_lineages_updated,
                    help: "Existing lineages extended by an observation of the night",
                }
                Counter {
                    label: "New",
                    value: summary.n_new_lineages,
                    help: "Lineages seeded by the night",
                    accent: "text-secondary",
                }
                Counter {
                    label: "Trashed",
                    value: summary.n_trashed,
                    help: "Protected lineages moved to the trash when the night closed",
                }
            }
            if summary.n_reactivated > 0 {
                p { class: "text-xs opacity-70",
                    "{grouped_count(summary.n_reactivated)} lineages reactivated from the trash when the night opened."
                }
            }
        }
    }
}

/// The badge of what has become of a lineage: its class, "Trashed" or
/// "Removed".
#[component]
pub fn LineageFateBadge(fate: LineageFate) -> Element {
    match fate {
        LineageFate::Active(class) => rsx! {
            span { class: "badge badge-sm {class.badge_class()}", "{class}" }
        },
        LineageFate::Trashed(class) => rsx! {
            span {
                class: "badge badge-sm badge-error badge-outline",
                title: "In the trash ({class})",
                "Trashed"
            }
        },
        LineageFate::Removed => rsx! {
            span {
                class: "badge badge-sm badge-ghost",
                title: "No longer tracked: archived from the trash, or dropped by the tracker",
                "Removed"
            }
        },
    }
}

/// One line of the list: the lineage (a link while it still exists) and
/// its badges.
#[component]
fn NightLineageRow(lineage: NightLineage) -> Element {
    let removed = lineage.fate == LineageFate::Removed;
    rsx! {
        li { class: "flex items-center justify-between gap-2 py-1.5 px-1 border-b border-base-200 last:border-0",
            if removed {
                span { class: "font-mono text-sm opacity-60", "{lineage.lineage_designation}" }
            } else {
                Link {
                    to: Route::LineagePage {
                        lineage_id: lineage.lineage_designation.clone(),
                    },
                    class: "link link-primary link-hover font-mono text-sm",
                    "{lineage.lineage_designation}"
                }
            }
            div { class: "flex items-center gap-1",
                if lineage.is_new {
                    span { class: "badge badge-sm badge-secondary", "new" }
                }
                LineageFateBadge { fate: lineage.fate }
            }
        }
    }
}

/// The paginated list of the lineages a night touched, with an
/// All / New switch. Keyset pagination: a stack of the cursors of the
/// pages already seen makes "Previous" free.
#[component]
fn NightLineageList(night_id: i64, summary: NightSummary) -> Element {
    let mut filter = use_signal(|| LineageFilter::All);
    // Cursors of the pages before the current one; empty on the first page.
    let mut cursors = use_signal(Vec::<i64>::new);

    // A new night starts on the first page of all its lineages.
    // `peek`: the reset must not subscribe to what it writes, and skipping
    // a no-op write spares a second fetch on mount.
    use_effect(use_reactive!(|(night_id,)| {
        let _ = night_id;
        if *filter.peek() != LineageFilter::All {
            filter.set(LineageFilter::All);
        }
        if !cursors.peek().is_empty() {
            cursors.set(Vec::new());
        }
    }));

    let page = use_resource(use_reactive!(|(night_id,)| async move {
        let only_new = filter() == LineageFilter::New;
        let after = cursors().last().copied();
        list_night_lineages(night_id, only_new, after, NIGHT_LINEAGES_PAGE).await
    }));

    let total = match filter() {
        LineageFilter::All => summary.n_lineages_updated + summary.n_new_lineages,
        LineageFilter::New => summary.n_new_lineages,
    };
    let page_index = cursors.read().len();
    let first_row = page_index as i64 * NIGHT_LINEAGES_PAGE + 1;

    let mut set_filter = move |next: LineageFilter| {
        if filter() != next {
            filter.set(next);
            cursors.set(Vec::new());
        }
    };

    rsx! {
        div { class: "flex flex-col gap-2",
            div { class: "flex items-center justify-between gap-2 mt-1",
                h3 { class: "text-xs font-semibold uppercase tracking-wide opacity-60",
                    "Lineages"
                }
                div { class: "tabs tabs-box tabs-xs",
                    button {
                        r#type: "button",
                        class: if filter() == LineageFilter::All { "tab tab-active" } else { "tab" },
                        onclick: move |_| set_filter(LineageFilter::All),
                        "All ({grouped_count(summary.n_lineages_updated + summary.n_new_lineages)})"
                    }
                    button {
                        r#type: "button",
                        class: if filter() == LineageFilter::New { "tab tab-active" } else { "tab" },
                        onclick: move |_| set_filter(LineageFilter::New),
                        "New ({grouped_count(summary.n_new_lineages)})"
                    }
                }
            }
            match &*page.read() {
                None => rsx! {
                    div { class: "flex justify-center py-6",
                        span { class: "loading loading-spinner loading-sm" }
                    }
                },
                Some(Err(e)) => rsx! {
                    div { class: "alert alert-error text-sm", "{e}" }
                },
                Some(Ok(page)) if page.lineages.is_empty() => rsx! {
                    p { class: "text-sm opacity-60 py-4 text-center", "No lineage." }
                },
                Some(Ok(page)) => {
                    let last_row = first_row + page.lineages.len() as i64 - 1;
                    let next_after = page.next_after;
                    rsx! {
                        ul { class: "flex flex-col",
                            for lineage in page.lineages.iter().cloned() {
                                NightLineageRow { key: "{lineage.lineage_id}", lineage }
                            }
                        }
                        div { class: "flex items-center justify-between gap-2",
                            span { class: "text-xs opacity-60", "{first_row}–{last_row} of {grouped_count(total)}" }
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
                                    disabled: next_after.is_none(),
                                    onclick: move |_| {
                                        if let Some(after) = next_after {
                                            cursors.write().push(after);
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
}
