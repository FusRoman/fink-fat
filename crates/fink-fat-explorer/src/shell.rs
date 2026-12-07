//! The app shell: the navbar shared by every page, around the routed page.
//!
//! [`AppShell`] is the outermost router layout. It creates the app-wide
//! state once (the nights overview, the snapshot refresh) so that moving
//! from page to page neither refetches nor resets it.

use dioxus::prelude::*;

use crate::homepage::{
    refresh_control::{use_provide_snapshot_refresh, SnapshotRefresh},
    tools_menu::ToolsMenu,
};
use crate::nights::{night_date, use_provide_nights_overview};
use crate::Route;

/// The sections of the navbar, in display order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    Nights,
    Population,
    Lineages,
    CrossMatch,
    Submission,
    Api,
}

impl Section {
    /// Every section, in navbar order.
    const ALL: [Section; 6] = [
        Self::Nights,
        Self::Population,
        Self::Lineages,
        Self::CrossMatch,
        Self::Submission,
        Self::Api,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Nights => "Nights",
            Self::Population => "Population",
            Self::Lineages => "Lineages",
            Self::CrossMatch => "Cross-match",
            Self::Submission => "Submission",
            Self::Api => "API",
        }
    }

    /// Where the section's link leads.
    fn route(self) -> Route {
        match self {
            Self::Nights => Route::NightsPage { night: None },
            Self::Population => Route::PopulationPage {},
            Self::Lineages => Route::LineagesPage {
                search: String::new(),
            },
            Self::CrossMatch => Route::CrossMatchDashboardPage {},
            Self::Submission => Route::SubmissionDashboardPage {},
            Self::Api => Route::ApiDocsPage {},
        }
    }

    /// Whether the section is shown on the public instance. Submission
    /// only holds admin actions.
    fn is_public(self) -> bool {
        self != Self::Submission
    }

    /// The section a route belongs to, `None` for the pages reached from
    /// another one (a lineage, an admin tool).
    fn of(route: &Route) -> Option<Self> {
        match route {
            Route::NightsPage { .. } => Some(Self::Nights),
            Route::PopulationPage {} | Route::Orbit3DPage {} => Some(Self::Population),
            Route::LineagesPage { .. } | Route::LineagePage { .. } | Route::OrbitFitPage { .. } => {
                Some(Self::Lineages)
            }
            Route::CrossMatchDashboardPage {} => Some(Self::CrossMatch),
            Route::SubmissionDashboardPage {} => Some(Self::Submission),
            Route::ApiDocsPage {} => Some(Self::Api),
            Route::BulkOrbitFitPage {} | Route::BulkCndPage {} | Route::BulkSkybotPage {} => None,
        }
    }
}

/// Outermost router layout: the navbar, then the page.
#[component]
pub fn AppShell() -> Element {
    use_provide_nights_overview();
    let refresh = use_provide_snapshot_refresh();

    rsx! {
        NavBar { refresh }
        div { class: "flex-1 flex flex-col", Outlet::<Route> {} }
    }
}

/// The navbar: the sections, the data freshness and, on the admin
/// instance, the Tools menu.
#[component]
fn NavBar(refresh: SnapshotRefresh) -> Element {
    let current = Section::of(&use_route::<Route>());
    let is_admin = crate::access::use_access_level().is_admin();
    let sections: Vec<Section> = Section::ALL
        .into_iter()
        .filter(|section| is_admin || section.is_public())
        .collect();

    rsx! {
        div { class: "navbar bg-base-100 shadow-sm px-4 gap-2 sticky top-0 z-30 min-h-14",
            div { class: "navbar-start gap-1 w-auto",
                // Small screens: the sections in a dropdown.
                div { class: "dropdown lg:hidden",
                    div {
                        tabindex: "0",
                        role: "button",
                        class: "btn btn-ghost btn-sm btn-square",
                        "aria-label": "Menu",
                        "☰"
                    }
                    ul {
                        tabindex: "0",
                        class: "menu menu-sm dropdown-content bg-base-100 rounded-box shadow-lg z-40 mt-2 w-52 p-2",
                        for section in sections.iter().copied() {
                            li { key: "{section.label()}",
                                Link {
                                    to: section.route(),
                                    class: if current == Some(section) { "menu-active" } else { "" },
                                    "{section.label()}"
                                }
                            }
                        }
                    }
                }
                Link {
                    to: Route::NightsPage { night: None },
                    class: "flex items-center px-2 mr-2 shrink-0",
                    "aria-label": "Fink-FAT explorer, home",
                    // Copy of the repository's `assets/logo/fink-fat-lockup.svg`:
                    // the explorer's Docker build context only holds `crates/`.
                    img {
                        src: asset!("/assets/fink-fat-lockup.svg"),
                        alt: "Fink-FAT, asteroid tracker",
                        class: "h-11 w-auto",
                    }
                }
            }
            div { class: "navbar-center hidden lg:flex",
                ul { class: "menu menu-horizontal menu-sm gap-1 px-1",
                    for section in sections.iter().copied() {
                        li { key: "{section.label()}",
                            Link {
                                to: section.route(),
                                class: if current == Some(section) { "menu-active" } else { "" },
                                "{section.label()}"
                            }
                        }
                    }
                }
            }
            div { class: "navbar-end gap-2 flex-1",
                DataFreshness {}
                if is_admin {
                    span {
                        class: "badge badge-warning badge-sm font-semibold",
                        title: "Admin instance: the actions that write to the database are enabled",
                        "ADMIN"
                    }
                    ToolsMenu {
                        refresh: refresh.ui.read().clone(),
                        on_refresh: move |force| refresh.request(force),
                    }
                }
            }
        }
    }
}

/// "Data as of `<night>`": the last night the database was synced to.
#[component]
fn DataFreshness() -> Element {
    let overview = crate::nights::use_nights_overview();
    let as_of = match &*overview.read() {
        Some(Ok(overview)) => overview.data_as_of(),
        _ => None,
    };
    let Some(night_id) = as_of else {
        return rsx! {};
    };
    let date = night_date(night_id);
    rsx! {
        span {
            class: "badge badge-ghost badge-sm whitespace-nowrap hidden md:inline-flex",
            title: "Last night published by the streaming pipeline (MJD {night_id})",
            "Data as of {date}"
        }
    }
}
