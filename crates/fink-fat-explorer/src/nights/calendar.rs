//! The month calendar of the nights: one cell per day, colored by the
//! number of alerts received on a log scale.
//!
//! Plain Dioxus over daisyUI primitives (`card`, `join`, `btn`, `tooltip`),
//! no JavaScript widget: the cells carry data (a continuous opacity, a
//! count, a tooltip), which the date pickers daisyUI styles cannot show,
//! and the page renders complete on the server.

use std::collections::HashMap;

use dioxus::prelude::*;

use crate::nights::{
    calendar_math::{
        compact_count, grouped_count, log_alpha, month_grid, YearMonth, ALPHA_MIN, WEEKDAY_LABELS,
    },
    data::{list_night_summaries, NightCounts},
};

/// Above this opacity the cell's background is dark enough to need the
/// primary color's contrasting text.
const CONTRAST_ALPHA: f32 = 0.55;

/// Background of a cell: the primary color at `alpha` opacity.
///
/// # Arguments
/// * `alpha` — `0.0` (transparent) to `1.0`, see
///   [`crate::nights::calendar_math::log_alpha`].
fn cell_style(alpha: f32) -> String {
    let percent = (alpha.clamp(0.0, 1.0) * 100.0).round();
    format!("background-color: color-mix(in oklab, var(--color-primary) {percent}%, transparent);")
}

/// The calendar of one month.
///
/// # Props
/// * `month` — the month shown.
/// * `selected` — the night of the side panel, outlined.
/// * `latest` — the latest night, the target of the "Latest" button.
/// * `max_received` — the top of the color scale.
/// * `on_navigate` — called with the month to show.
/// * `on_select` — called with the `night_id` of a clicked night.
#[component]
pub fn NightCalendar(
    month: YearMonth,
    selected: Option<i64>,
    latest: Option<i64>,
    max_received: i64,
    on_navigate: EventHandler<YearMonth>,
    on_select: EventHandler<i64>,
) -> Element {
    let nights = use_resource(use_reactive!(|(month,)| async move {
        let (from, to) = month.night_id_range();
        list_night_summaries(from, to).await
    }));

    let by_night: HashMap<i64, NightCounts> = match &*nights.read() {
        Some(Ok(rows)) => rows.iter().map(|row| (row.night_id, *row)).collect(),
        _ => HashMap::new(),
    };
    let error = match &*nights.read() {
        Some(Err(e)) => Some(e.to_string()),
        _ => None,
    };
    let loading = nights.read().is_none();
    let latest_month = latest.map(|night| YearMonth::of(super::night_date(night)));
    let grid = month_grid(month);

    rsx! {
        div { class: "card bg-base-100 shadow-sm",
            div { class: "card-body gap-3 p-4 md:p-5",
                div { class: "flex flex-wrap items-center justify-between gap-2",
                    h2 { class: "card-title text-lg",
                        "{month.label()}"
                        if loading {
                            span { class: "loading loading-spinner loading-xs opacity-60" }
                        }
                    }
                    div { class: "join",
                        button {
                            class: "join-item btn btn-sm",
                            r#type: "button",
                            title: "Previous month",
                            onclick: move |_| on_navigate.call(month.previous()),
                            "‹"
                        }
                        button {
                            class: "join-item btn btn-sm",
                            r#type: "button",
                            disabled: latest_month.is_none() || latest_month == Some(month),
                            title: "Month of the latest night",
                            onclick: move |_| {
                                if let Some(target) = latest_month {
                                    on_navigate.call(target);
                                }
                            },
                            "Latest"
                        }
                        button {
                            class: "join-item btn btn-sm",
                            r#type: "button",
                            title: "Next month",
                            onclick: move |_| on_navigate.call(month.next()),
                            "›"
                        }
                    }
                }

                if let Some(message) = error {
                    div { class: "alert alert-error text-sm", "{message}" }
                }

                div { class: "grid grid-cols-7 gap-1",
                    for label in WEEKDAY_LABELS {
                        div {
                            key: "{label}",
                            class: "text-center text-xs font-medium opacity-60 pb-1",
                            "{label}"
                        }
                    }
                    for (week, days) in grid.iter().enumerate() {
                        for (weekday, day) in days.iter().enumerate() {
                            match day {
                                None => rsx! {
                                    div { key: "empty-{week}-{weekday}", class: "h-14" }
                                },
                                Some(day) => {
                                    let night_id = month.night_id(*day);
                                    rsx! {
                                        CalendarCell {
                                            key: "{night_id}",
                                            day: *day,
                                            night_id,
                                            counts: by_night.get(&night_id).copied(),
                                            max_received,
                                            is_selected: selected == Some(night_id),
                                            on_select,
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                CalendarLegend { max_received }
            }
        }
    }
}

/// One day of the grid: a button when the night has a summary, a muted
/// day number otherwise.
#[component]
fn CalendarCell(
    day: u8,
    night_id: i64,
    counts: Option<NightCounts>,
    max_received: i64,
    is_selected: bool,
    on_select: EventHandler<i64>,
) -> Element {
    let Some(counts) = counts else {
        return rsx! {
            div { class: "h-14 rounded-box flex items-start justify-start p-1.5 text-xs opacity-40",
                "{day}"
            }
        };
    };

    let alpha = log_alpha(counts.n_received, max_received);
    let style = cell_style(alpha);
    let text = if alpha > CONTRAST_ALPHA {
        "text-primary-content"
    } else {
        ""
    };
    let ring = if is_selected {
        "ring-2 ring-offset-2 ring-offset-base-100 ring-secondary"
    } else {
        ""
    };
    let tip = format!(
        "{} received · {} accepted · {} new lineages",
        grouped_count(counts.n_received),
        grouped_count(counts.n_accepted),
        grouped_count(counts.n_new_lineages),
    );
    let received = compact_count(counts.n_received);

    rsx! {
        div { class: "tooltip", "data-tip": "{tip}",
            button {
                r#type: "button",
                class: "h-14 w-full rounded-box border border-base-300 flex flex-col items-start justify-between p-1.5 cursor-pointer transition hover:brightness-110 hover:border-primary {text} {ring}",
                style: "{style}",
                "aria-pressed": "{is_selected}",
                onclick: move |_| on_select.call(night_id),
                span { class: "text-xs font-semibold", "{day}" }
                span { class: "text-[0.7rem] leading-none self-end opacity-90", "{received}" }
            }
        }
    }
}

/// The color scale under the grid: from one alert to the busiest night.
#[component]
fn CalendarLegend(max_received: i64) -> Element {
    let gradient = format!(
        "background-image: linear-gradient(to right, \
         color-mix(in oklab, var(--color-primary) {}%, transparent), var(--color-primary));",
        (ALPHA_MIN * 100.0).round()
    );
    let max = grouped_count(max_received);
    rsx! {
        div { class: "flex flex-wrap items-center gap-2 text-xs opacity-80",
            span { "Alerts received per night (log scale):" }
            span { "1" }
            div {
                class: "h-2.5 w-32 rounded-full border border-base-300",
                style: "{gradient}",
            }
            span { "{max}" }
            span { class: "opacity-60 ml-2", "Greyed-out day: no night published" }
        }
    }
}
