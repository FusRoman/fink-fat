//! The population views: the (a, e) distribution, the 3D orbits and the
//! lineage table, all served by the in-RAM snapshot ([`snapshot`]) and
//! filtered by one shared legend and one "latest night" switch
//! ([`PopulationShell`], [`scope`]).

pub mod branch_tab;
pub mod dynamic_pop_plot;
pub mod family;
pub mod interaction;
pub mod lineage_class;
mod lineage_table_glossary;
pub mod orbit3d_plot;
mod orbit3d_population_glossary;
mod population_plot_glossary;
pub mod quality_tier;
pub mod refresh_control;
pub mod refresh_status;
pub mod scope;
#[cfg(feature = "server")]
pub mod series_route;
pub mod series_wire;
#[cfg(feature = "server")]
pub mod snapshot;
#[cfg(feature = "server")]
pub mod snapshot_refresh;
pub mod stats_count;
pub(crate) mod tools_menu;

use dioxus::prelude::*;
use std::collections::HashSet;

use crate::homepage::{
    branch_tab::BranchTab,
    dynamic_pop_plot::{use_population_series, DynamicPopPlot, PopulationLegendBar},
    family::DynamicalFamily,
    lineage_class::{LineageClass, HIDDEN_BY_DEFAULT},
    orbit3d_plot::Orbit3DPlot,
    quality_tier::QualityTier,
    refresh_control::use_snapshot_refresh,
    scope::PopulationScope,
    stats_count::StatsBanner,
};
use crate::nights::{night_date, use_nights_overview};
use crate::Route;

/// The filters and data shared by the three population views (the (a, e)
/// plot, the 3D view and the lineage table), held by [`PopulationShell`]
/// so that they survive a switch between the three routes.
#[derive(Clone, Copy, PartialEq)]
struct PopulationContext {
    /// Families the user toggled off in the legend. Storing the *hidden*
    /// set rather than the visible one means the empty default reads as
    /// "no filter", so no component needs the full list of families.
    hidden_families: Signal<HashSet<DynamicalFamily>>,
    /// Same idea, for the quality-tier chips.
    hidden_tiers: Signal<HashSet<QualityTier>>,
    /// Lineage classes turned off. Unlike the two sets above it does not
    /// start empty: seeds and young lineages are hidden until the user
    /// turns them on (see `lineage_class` for why).
    hidden_classes: Signal<HashSet<LineageClass>>,
    /// Every lineage, or only those of the latest night: set by
    /// [`LatestNightSwitch`], applied on top of the three sets above.
    scope: Signal<PopulationScope>,
    /// The (a, e) series, read by the legend (counts) and the (a, e) plot.
    orbital_data: Resource<dynamic_pop_plot::PopulationSeries>,
    /// Bumped when a snapshot rebuild lands (see `refresh_control`).
    refresh_token: Signal<u64>,
}

/// One tab of the population views: its label and its route.
struct PopulationTab {
    label: &'static str,
    route: Route,
}

/// The tabs of [`PopulationShell`], in display order.
fn population_tabs() -> [PopulationTab; 3] {
    [
        PopulationTab {
            label: "a / e distribution",
            route: Route::PopulationPage {},
        },
        PopulationTab {
            label: "3D orbits",
            route: Route::Orbit3DPage {},
        },
        PopulationTab {
            label: "Lineage table",
            route: Route::LineagesPage {
                search: String::new(),
            },
        },
    ]
}

/// Whether two routes are the same population view, ignoring the lineage
/// table's search text.
fn same_view(a: &Route, b: &Route) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

/// Router layout of the population views (`/population`,
/// `/population/3d`, `/lineages`): the tabs switching between them, the
/// "latest night" switch and the snapshot counters, the legend that filters
/// all three views, then the view itself.
///
/// The layout stays mounted while the user switches tabs, so the filters
/// and the (a, e) series are kept rather than fetched again. Everything
/// here is served by the in-RAM snapshot
/// ([`crate::homepage::snapshot`]).
#[component]
pub fn PopulationShell() -> Element {
    let refresh_token = use_snapshot_refresh().token;
    let hidden_families = use_signal(HashSet::<DynamicalFamily>::new);
    let hidden_tiers = use_signal(HashSet::<QualityTier>::new);
    let hidden_classes = use_signal(|| HIDDEN_BY_DEFAULT.into_iter().collect::<HashSet<_>>());
    let scope = use_signal(PopulationScope::default);
    let orbital_data = use_population_series(refresh_token, hidden_classes, scope);
    use_context_provider(|| PopulationContext {
        hidden_families,
        hidden_tiers,
        hidden_classes,
        scope,
        orbital_data,
        refresh_token,
    });

    let current = use_route::<Route>();

    rsx! {
        div { class: "flex-1 bg-base-200 flex flex-col gap-4 p-4 md:p-6",
            div { class: "flex flex-wrap items-center justify-between gap-3",
                div { class: "tabs tabs-box bg-base-100 shadow-sm",
                    for tab in population_tabs() {
                        Link {
                            key: "{tab.label}",
                            to: tab.route.clone(),
                            class: if same_view(&current, &tab.route) { "tab tab-active" } else { "tab" },
                            "{tab.label}"
                        }
                    }
                }
                div { class: "flex flex-wrap items-center gap-3",
                    LatestNightSwitch { scope, refresh_token }
                    div { class: "bg-base-100 rounded-box shadow-sm px-4 py-2",
                        StatsBanner { refresh_token }
                    }
                }
            }
            // Folds away to give the plots the whole height; open by
            // default, since it shows that seeds and young lineages are
            // hidden.
            details { class: "collapse collapse-arrow bg-base-100 shadow-sm", open: true,
                summary { class: "collapse-title text-sm font-medium min-h-0 py-3",
                    "Filters: dynamical family, orbit quality, lineage class"
                }
                div { class: "collapse-content px-0 pb-0",
                    PopulationLegendBar {
                        orbital_data,
                        hidden_families,
                        hidden_tiers,
                        hidden_classes,
                        scope,
                        refresh_token,
                    }
                }
            }
            div { class: "flex flex-col flex-1 min-h-0", Outlet::<Route> {} }
        }
    }
}

/// `/population`: the (a, e) distribution.
#[component]
pub fn PopulationPage() -> Element {
    let ctx = use_context::<PopulationContext>();
    rsx! {
        DynamicPopPlot {
            orbital_data: ctx.orbital_data,
            hidden_families: ctx.hidden_families,
            hidden_tiers: ctx.hidden_tiers,
        }
    }
}

/// `/population/3d`: the 3D orbits.
#[component]
pub fn Orbit3DPage() -> Element {
    let ctx = use_context::<PopulationContext>();
    rsx! {
        Orbit3DPlot {
            hidden_classes: ctx.hidden_classes,
            scope: ctx.scope,
            refresh_token: ctx.refresh_token,
        }
    }
}

/// `/lineages?search=…`: the lineage table, filtered by the designation
/// typed in its search field (kept in the URL, so a filtered table can be
/// shared).
#[component]
pub fn LineagesPage(search: String) -> Element {
    let ctx = use_context::<PopulationContext>();
    let navigator = use_navigator();

    rsx! {
        div { class: "flex-1 min-h-0 flex flex-col gap-3",
            label { class: "input input-sm w-full max-w-sm bg-base-100",
                span { class: "opacity-60", "🔍" }
                input {
                    r#type: "search",
                    placeholder: "Filter by designation…",
                    value: "{search}",
                    // `replace`, not `push`: one history entry per visit,
                    // not per keystroke.
                    oninput: move |evt| {
                        navigator
                            .replace(Route::LineagesPage {
                                search: evt.value(),
                            });
                    },
                }
            }
            BranchTab {
                search_query: search.clone(),
                hidden_families: ctx.hidden_families,
                hidden_tiers: ctx.hidden_tiers,
                hidden_classes: ctx.hidden_classes,
                scope: ctx.scope,
                refresh_token: ctx.refresh_token,
            }
        }
    }
}

/// The "latest night" switch of [`PopulationShell`]: on, the three
/// population views only show the lineages the latest night extended or
/// seeded ([`PopulationScope::LatestNight`]), still filtered by the legend.
///
/// The night shown next to the switch comes from the nights overview the
/// app shell already loaded ([`use_nights_overview`]), which names the same
/// night as the snapshot: the latest `night_summary` row. The overview is
/// reloaded when a snapshot rebuild lands, so the date follows the data
/// after a nightly sync. Disabled until a night has been published.
///
/// # Arguments
/// * `scope` — the scope the switch sets.
/// * `refresh_token` — bumped after a snapshot rebuild lands.
#[component]
fn LatestNightSwitch(mut scope: Signal<PopulationScope>, refresh_token: Signal<u64>) -> Element {
    let mut overview = use_nights_overview();
    // The token the page was opened with: the overview was loaded with the
    // app shell, so only a later rebuild calls for a reload.
    let opened_with = use_hook(|| *refresh_token.peek());
    use_effect(move || {
        if refresh_token() != opened_with {
            overview.restart();
        }
    });

    let latest_night = match &*overview.read() {
        Some(Ok(overview)) => overview.default_night(),
        _ => None,
    };
    let checked = scope() == PopulationScope::LatestNight;

    rsx! {
        div {
            class: "tooltip tooltip-bottom",
            "data-tip": "Only the lineages the latest night extended or seeded, in the plots and the table",
            label { class: "label cursor-pointer gap-2 bg-base-100 rounded-box shadow-sm px-4 py-2 text-sm text-base-content",
                input {
                    r#type: "checkbox",
                    class: "toggle toggle-primary toggle-sm",
                    checked,
                    disabled: latest_night.is_none(),
                    onchange: move |evt| {
                        scope
                            .set(
                                if evt.checked() {
                                    PopulationScope::LatestNight
                                } else {
                                    PopulationScope::All
                                },
                            );
                    },
                }
                span { class: "font-medium", "Latest night only" }
                if let Some(night_id) = latest_night {
                    span { class: "badge badge-ghost badge-sm font-mono", "{night_date(night_id)}" }
                }
            }
        }
    }
}
