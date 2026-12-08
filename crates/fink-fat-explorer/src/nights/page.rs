//! `/` — the homepage: what the streaming pipeline did, night by night.

use dioxus::prelude::*;

use crate::nights::{
    calendar::NightCalendar,
    calendar_math::{grouped_count, YearMonth},
    data::{NightCounts, NightsOverview},
    night_date,
    panel::NightPanel,
    timeline::RecentNightsTimeline,
    use_nights_overview,
};
use crate::Route;

/// The homepage.
///
/// # Props
/// * `night` — the night of the side panel (`/?night=<night_id>`);
///   `None` opens the latest night.
#[component]
pub fn NightsPage(night: Option<i64>) -> Element {
    let overview = use_nights_overview();

    rsx! {
        div { class: "flex-1 bg-base-200 flex flex-col gap-4 p-4 md:p-6",
            match &*overview.read() {
                None => rsx! {
                    div { class: "flex justify-center py-16",
                        span { class: "loading loading-spinner loading-lg" }
                    }
                },
                Some(Err(e)) => rsx! {
                    div { class: "alert alert-error", "Could not load the nights: {e}" }
                },
                Some(Ok(overview)) => rsx! {
                    NightsContent { overview: overview.clone(), night }
                },
            }
        }
    }
}

/// The homepage once the overview is loaded.
#[component]
fn NightsContent(overview: NightsOverview, night: Option<i64>) -> Element {
    let navigator = use_navigator();
    let selected = night.or(overview.default_night());

    // The month shown: the selected night's, until the user browses.
    let mut month = use_signal(|| selected.map(|n| YearMonth::of(night_date(n))));
    // A night picked elsewhere (timeline, back button) brings its month.
    use_effect(use_reactive!(|(selected,)| {
        if let Some(n) = selected {
            month.set(Some(YearMonth::of(night_date(n))));
        }
    }));

    let Some(shown_month) = month() else {
        return rsx! {
            div { class: "hero bg-base-100 rounded-box shadow-sm py-16",
                div { class: "hero-content text-center flex-col",
                    h1 { class: "text-2xl font-bold", "No night published yet" }
                    p { class: "opacity-70 max-w-md",
                        "The calendar fills in as the streaming pipeline publishes nights. The population views and the lineage table already show what is in the database."
                    }
                    Link {
                        to: Route::PopulationPage {},
                        class: "btn btn-primary btn-sm",
                        "Open the population view"
                    }
                }
            }
        };
    };

    let select = move |night_id: i64| {
        navigator.replace(Route::NightsPage {
            night: Some(night_id),
        });
    };

    rsx! {
        if let Some(latest) = overview.recent.first() {
            LatestNightStats { night: *latest }
        }
        // Small screens stack calendar, panel, timeline: the panel comes
        // right after the calendar that selects its night. Large screens put
        // the panel in its own column, beside both. Rows `auto 1fr`: the
        // panel spans a flexible row, so its height does not stretch the
        // calendar's row (an item spanning only `auto` rows would spread its
        // height over both, opening a gap above the timeline).
        div { class: "grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,30rem)] lg:grid-rows-[auto_1fr] items-start",
            div { class: "min-w-0 lg:col-start-1 lg:row-start-1",
                NightCalendar {
                    month: shown_month,
                    selected,
                    latest: overview.default_night(),
                    max_received: overview.max_received,
                    on_navigate: move |target| month.set(Some(target)),
                    on_select: select,
                }
            }
            div { class: "min-w-0 lg:col-start-2 lg:row-start-1 lg:row-span-2",
                if let Some(night_id) = selected {
                    NightPanel { night_id }
                }
            }
            div { class: "min-w-0 lg:col-start-1 lg:row-start-2",
                RecentNightsTimeline {
                    nights: overview.recent.clone(),
                    selected,
                    on_select: select,
                }
            }
        }
    }
}

/// The headline figures of the latest night, above everything else.
#[component]
fn LatestNightStats(night: NightCounts) -> Element {
    let date = night_date(night.night_id);
    rsx! {
        div { class: "flex flex-col gap-1",
            h1 { class: "text-sm font-medium opacity-70", "Latest night · {date}" }
            // Two by two on small screens, one row from `md` on.
            div { class: "stats grid-flow-row grid-cols-2 md:grid-flow-col md:grid-cols-none bg-base-100 shadow-sm w-full",
                div { class: "stat",
                    div { class: "stat-title", "Alerts received" }
                    div { class: "stat-value text-primary text-2xl md:text-3xl",
                        "{grouped_count(night.n_received)}"
                    }
                    div { class: "stat-desc", "{grouped_count(night.n_accepted)} accepted" }
                }
                div { class: "stat",
                    div { class: "stat-title", "Lineages updated" }
                    div { class: "stat-value text-2xl md:text-3xl", "{grouped_count(night.n_lineages_updated)}" }
                    div { class: "stat-desc", "extended by the night" }
                }
                div { class: "stat",
                    div { class: "stat-title", "New lineages" }
                    div { class: "stat-value text-secondary text-2xl md:text-3xl",
                        "{grouped_count(night.n_new_lineages)}"
                    }
                    div { class: "stat-desc", "seeded by the night" }
                }
                div { class: "stat",
                    div { class: "stat-title", "Trashed" }
                    div { class: "stat-value text-2xl md:text-3xl", "{grouped_count(night.n_trashed)}" }
                    div { class: "stat-desc", "protected lineages gone stale" }
                }
            }
        }
    }
}
