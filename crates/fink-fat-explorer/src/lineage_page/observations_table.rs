use crate::format_epoch::iso_utc;
use crate::survey::observation_link;
use dioxus::prelude::*;
use serde::{Deserialize, Serialize};

use super::observations_table_glossary::ObservationsTableGlossary;

/// One real observation belonging to a lineage's best branch, in track
/// order. Now defined in the shared [`fink_fat_ades::model`] crate (the
/// `fink-fat submit` CLI needs the exact same shape to build an ADES
/// document from its own, synchronous-`postgres`-backed query) and
/// re-exported here under this module's original path.
pub use fink_fat_ades::model::ObservationRow;

/// The lineage page's Fink link for one observation — an inherent method
/// can't be added to [`ObservationRow`] directly (it's defined in another
/// crate), so this extension trait keeps the `obs.link()` call site.
trait ObservationRowExt {
    /// Fink portal page of the observation's object (see
    /// [`observation_link`]).
    fn link(&self) -> String;
}

impl ObservationRowExt for ObservationRow {
    fn link(&self) -> String {
        observation_link(&self.object_id, self.survey)
    }
}

#[cfg(feature = "server")]
#[derive(sqlx::FromRow)]
struct ObservationRowSql {
    id: i64,
    object_id: String,
    position: i32,
    mjd_tt: f64,
    ra: f64,
    ra_err: f64,
    dec: f64,
    dec_err: f64,
    magnitude: f64,
    mag_err: f64,
    filter: i16,
    mpc_code_obs: String,
    survey: String,
    night_id: i64,
}

/// Maps a raw SQL row into the shared, DB-client-agnostic [`ObservationRow`].
/// A plain function rather than `impl From<ObservationRowSql> for
/// ObservationRow`: with `ObservationRow` now defined in `fink-fat-ades`,
/// that impl would implement a foreign trait (`From`) for a foreign type
/// from this crate's `ObservationRowSql` parameter, which the orphan rule
/// only allows when the target type itself is local.
///
/// # Errors
/// An `observations.survey` value naming no known survey (excluded by the
/// column's `CHECK` constraint, so a schema mismatch).
#[cfg(feature = "server")]
fn observation_row_from_sql(
    r: ObservationRowSql,
) -> Result<ObservationRow, fink_fat_ades::survey::UnknownSurvey> {
    Ok(ObservationRow {
        id: r.id,
        object_id: r.object_id,
        position: r.position,
        mjd_tt: r.mjd_tt,
        ra: r.ra,
        ra_err: r.ra_err,
        dec: r.dec,
        dec_err: r.dec_err,
        magnitude: r.magnitude,
        mag_err: r.mag_err,
        filter: r.filter,
        mpc_code_obs: r.mpc_code_obs,
        survey: r.survey.parse()?,
        night_id: r.night_id,
    })
}

/// Fetch a branch's observations in track order — the query shared by
/// [`get_lineage_observations`] and the ADES export server fn
/// (`crate::ades::server_fns::export_and_validate_ades`), so both read from
/// the exact same rows rather than duplicating the SQL.
#[cfg(feature = "server")]
pub(crate) async fn fetch_branch_observations(
    branch_id: i64,
) -> Result<Vec<ObservationRow>, sqlx::Error> {
    use crate::get_pool;

    let pool = get_pool().await;
    let rows: Vec<ObservationRowSql> =
        sqlx::query_as(fink_fat_sql::queries::branch::FETCH_BRANCH_OBSERVATIONS_QUERY)
            .bind(branch_id)
            .fetch_all(pool)
            .await?;

    rows.into_iter()
        .map(|row| observation_row_from_sql(row).map_err(|e| sqlx::Error::Decode(Box::new(e))))
        .collect()
}

/// A lineage's best branch (highest `cumulative_llr`) and its observations —
/// the single resolution point for "which branch does this lineage's page
/// operate on". Callers that need to act on that branch specifically (e.g.
/// `orbit_fit_page`, which must fit and later store results against the same
/// `branch_id` it displayed observations for) get it from here rather than
/// re-resolving "the lineage's best branch" independently, which previously
/// risked the fit page silently picking a different branch than the one its
/// observation list was built from.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageObservations {
    pub branch_id: i64,
    pub observations: Vec<ObservationRow>,
}

/// Every real observation of a lineage's best branch, ordered as they were
/// absorbed by the filter. `None` if the lineage has no branches at all.
#[server]
pub async fn get_lineage_observations(
    lineage_designation: String,
) -> Result<Option<LineageObservations>, ServerFnError> {
    use crate::orbit_fit::run::resolve_best_branch_id;

    let Some(branch_id) = resolve_best_branch_id(&lineage_designation)
        .await
        .map_err(ServerFnError::new)?
    else {
        return Ok(None);
    };

    let observations = fetch_branch_observations(branch_id)
        .await
        .map_err(|e| ServerFnError::new(e.to_string()))?;

    Ok(Some(LineageObservations {
        branch_id,
        observations,
    }))
}

/// Scrollable table of every observation used by the lineage's best branch —
/// position, epoch, sky position with errors, and photometry.
#[component]
pub fn ObservationsTable(observations: Vec<ObservationRow>) -> Element {
    let mut show_utc = use_signal(|| true);

    rsx! {
        div { class: "card bg-base-100 shadow-sm",
            div { class: "card-body",
                div { class: "flex items-center gap-2",
                    h2 { class: "card-title", "Observations ({observations.len()})" }
                    ObservationsTableGlossary {}
                }

                div { class: "max-h-[50vh] overflow-y-auto",
                    table { class: "table table-zebra table-pin-rows table-sm",
                        thead {
                            tr {
                                th { "#" }
                                th { "SourceId" }
                                th { "ObjectId" }
                                th {
                                    label { class: "flex items-center gap-2 cursor-pointer normal-case font-normal",
                                        span {
                                            class: if !show_utc() { "font-bold" } else { "text-base-content/50" },
                                            "MJD (TT)"
                                        }
                                        input {
                                            r#type: "checkbox",
                                            class: "toggle toggle-sm",
                                            checked: show_utc(),
                                            onchange: move |evt| show_utc.set(evt.checked()),
                                        }
                                        span {
                                            class: if show_utc() { "font-bold" } else { "text-base-content/50" },
                                            "ISO (UTC)"
                                        }
                                    }
                                }
                                th { "RA (deg)" }
                                th { "Dec (deg)" }
                                th { "Magnitude" }
                                th { "Filter" }
                                th { "Observatory" }
                            }
                        }
                        tbody {
                            for obs in &observations {
                                tr { key: "{obs.id}",
                                    td { "{obs.position}" }
                                    td { "{obs.id}" }
                                    td {
                                        a {
                                            href: "{obs.link()}",
                                            target: "_blank",
                                            rel: "noopener noreferrer",
                                            class: "link link-secondary",
                                            "{obs.object_id}"
                                        }
                                    }
                                    td {
                                        if show_utc() {
                                            "{iso_utc(obs.mjd_tt)}"
                                        } else {
                                            "{obs.mjd_tt:.5}"
                                        }
                                    }
                                    td {
                                        "{obs.ra.to_degrees():.6} ± {(obs.ra_err.to_degrees() * 3600.0):.3}\""
                                    }
                                    td {
                                        "{obs.dec.to_degrees():.6} ± {(obs.dec_err.to_degrees() * 3600.0):.3}\""
                                    }
                                    td { "{obs.magnitude:.2} ± {obs.mag_err:.2}" }
                                    td { "{obs.filter}" }
                                    td { "{obs.mpc_code_obs}" }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "server"))]
mod tests {
    use super::*;
    use fink_fat_ades::survey::Survey;

    fn sql_row(survey: &str) -> ObservationRowSql {
        ObservationRowSql {
            id: 171_264_337_291_771_995,
            object_id: "171264337157554278".to_string(),
            position: 1,
            mjd_tt: 61_371.26,
            ra: 0.92,
            ra_err: 1e-8,
            dec: -0.49,
            dec_err: 1e-8,
            magnitude: 17.88,
            mag_err: 0.01,
            filter: 3,
            mpc_code_obs: Survey::Lsst.mpc_code().to_string(),
            survey: survey.to_string(),
            night_id: 61_370,
        }
    }

    /// Both identifiers go through unchanged — the page links `object_id`
    /// (the `diaObjectId`) and keys rows by `id` (the `diaSourceId`).
    #[test]
    fn a_sql_row_keeps_both_identifiers_and_its_survey() {
        let row = observation_row_from_sql(sql_row("LSST")).unwrap();
        assert_eq!(row.id, 171_264_337_291_771_995);
        assert_eq!(row.object_id, "171264337157554278");
        assert_eq!(row.survey, Survey::Lsst);
        assert_eq!(
            crate::survey::observation_link(&row.object_id, row.survey),
            "https://lsst.fink-portal.org/171264337157554278"
        );
    }

    #[test]
    fn a_survey_the_explorer_does_not_know_is_an_error() {
        assert!(observation_row_from_sql(sql_row("WISE")).is_err());
    }
}
