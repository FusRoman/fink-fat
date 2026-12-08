//! The homepage: a calendar of the nights the streaming pipeline
//! published, colored by alerts received, with a side panel per night and
//! the latest nights.
//!
//! | Module | Holds |
//! |--------|-------|
//! | [`calendar_math`] | Pure date, grid and color-scale arithmetic |
//! | [`data`] | The types and server functions (SQL on `night_summary`, `night_lineage_updates`) |
//! | [`calendar`] | The month calendar |
//! | [`panel`] | The side panel of one night |
//! | [`timeline`] | The latest nights |
//! | [`page`] | The `/` route |
//!
//! The [`NightsOverview`] is loaded once per visit by the app shell
//! ([`use_provide_nights_overview`]): the navbar shows how fresh the data
//! is, and the homepage reads the same value.

pub mod calendar;
pub mod calendar_math;
pub mod data;
pub mod page;
pub mod panel;
pub mod timeline;

use dioxus::prelude::*;

use calendar_math::{night_id_to_civil_date, CivilDate};
use data::{get_nights_overview, NightsOverview};

/// Civil date of a night, the one conversion every component uses.
pub fn night_date(night_id: i64) -> CivilDate {
    night_id_to_civil_date(night_id)
}

/// The overview shared through the context.
#[derive(Clone, Copy, PartialEq)]
pub struct NightsOverviewResource(pub Resource<Result<NightsOverview, ServerFnError>>);

/// Starts loading the overview and provides it to every component below.
/// Called once, by the app shell.
pub fn use_provide_nights_overview() -> Resource<Result<NightsOverview, ServerFnError>> {
    let resource = use_resource(get_nights_overview);
    use_context_provider(|| NightsOverviewResource(resource)).0
}

/// The overview provided by the app shell.
pub fn use_nights_overview() -> Resource<Result<NightsOverview, ServerFnError>> {
    use_context::<NightsOverviewResource>().0
}
