//! The "Latest nights" list: what the streaming pipeline published
//! recently, newest first, each line opening its night in the panel.

use dioxus::prelude::*;

use crate::nights::{calendar_math::grouped_count, data::NightCounts, night_date};

/// The latest nights as a vertical timeline: a rule on the left, one
/// dot and one card per night.
///
/// # Props
/// * `nights` — newest first.
/// * `selected` — the night of the side panel, highlighted.
/// * `on_select` — called with the `night_id` of a clicked night.
#[component]
pub fn RecentNightsTimeline(
    nights: Vec<NightCounts>,
    selected: Option<i64>,
    on_select: EventHandler<i64>,
) -> Element {
    rsx! {
        div { class: "card bg-base-100 shadow-sm",
            div { class: "card-body gap-2 p-4 md:p-5",
                h2 { class: "card-title text-lg", "Latest nights" }
                if nights.is_empty() {
                    p { class: "text-sm opacity-60", "No night published yet." }
                }
                ul { class: "flex flex-col gap-2 border-l-2 border-base-300 ml-1.5 pl-4",
                    for night in nights.iter() {
                        li { key: "{night.night_id}", class: "relative",
                            span {
                                class: if selected == Some(night.night_id) { "absolute -left-[1.4rem] top-3 h-3 w-3 rounded-full bg-secondary ring-4 ring-base-100" } else { "absolute -left-[1.4rem] top-3 h-3 w-3 rounded-full bg-primary ring-4 ring-base-100" },
                            }
                            TimelineEntry {
                                night: *night,
                                is_selected: selected == Some(night.night_id),
                                on_select,
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One night of the timeline: its date and three figures.
#[component]
fn TimelineEntry(night: NightCounts, is_selected: bool, on_select: EventHandler<i64>) -> Element {
    let date = night_date(night.night_id);
    let border = if is_selected {
        "border-secondary"
    } else {
        "border-base-300 hover:border-primary"
    };
    rsx! {
        button {
            r#type: "button",
            class: "w-full text-left rounded-box border {border} px-3 py-2 transition cursor-pointer",
            onclick: move |_| on_select.call(night.night_id),
            div { class: "font-medium text-sm", "{date}" }
            div { class: "text-xs opacity-70 flex flex-wrap gap-x-3",
                span { "{grouped_count(night.n_accepted)} accepted" }
                span { class: "text-secondary", "{grouped_count(night.n_new_lineages)} new" }
                span { "{grouped_count(night.n_lineages_updated)} updated" }
                if night.n_trashed > 0 {
                    span { class: "text-error", "{grouped_count(night.n_trashed)} trashed" }
                }
            }
        }
    }
}
