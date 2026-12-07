//! The population views: the (a, e) distribution, the 3D orbits and the
//! lineage table, all served by the in-RAM snapshot ([`snapshot`]) and
//! filtered by one shared legend ([`PopulationShell`]).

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
    stats_count::StatsBanner,
};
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
/// `/population/3d`, `/lineages`): the snapshot counters, the legend that
/// filters all three views, the tabs switching between them, then the
/// view itself.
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
    let orbital_data = use_population_series(refresh_token, hidden_classes);
    use_context_provider(|| PopulationContext {
        hidden_families,
        hidden_tiers,
        hidden_classes,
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
                div { class: "bg-base-100 rounded-box shadow-sm px-4 py-2",
                    StatsBanner { refresh_token }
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
                refresh_token: ctx.refresh_token,
            }
        }
    }
}
