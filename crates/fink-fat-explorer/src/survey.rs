//! Fink endpoints of each alert survey.
//!
//! The survey itself is [`fink_fat_ades::survey::Survey`], shared with every
//! writer of `observations` (re-exported here). This module only adds what
//! the explorer needs from Fink, as the [`FinkEndpoints`] extension trait.

use serde_json::{json, Value};

pub use fink_fat_ades::survey::Survey;

/// Fink portal and API endpoints of a [`Survey`].
pub trait FinkEndpoints {
    /// Root of the survey's Fink portal; an object's page is this root
    /// followed by its `object_id`.
    fn portal_url(&self) -> &'static str;

    /// Fink `/api/v1/cutouts` endpoint of the survey.
    fn cutout_api_url(&self) -> &'static str;

    /// Body for a single-kind `/api/v1/cutouts` request. `object_id` and
    /// `alert_id` are `ObservationRow::object_id`/`::id`: ZTF identifies an
    /// alert by its object (`objectId`) plus its `candid`, LSST by its own
    /// `diaSourceId` alone. `kind_label` is `CutoutKind::label()`, passed as
    /// a plain string so this module has no dependency on the cutout
    /// feature module.
    fn cutout_request_body(&self, object_id: &str, alert_id: i64, kind_label: &str) -> Value;
}

impl FinkEndpoints for Survey {
    fn portal_url(&self) -> &'static str {
        match self {
            Survey::Ztf => "https://ztf.fink-portal.org/",
            Survey::Lsst => "https://lsst.fink-portal.org/",
        }
    }

    fn cutout_api_url(&self) -> &'static str {
        match self {
            Survey::Ztf => "https://api.ztf.fink-portal.org/api/v1/cutouts",
            Survey::Lsst => "https://api.lsst.fink-portal.org/api/v1/cutouts",
        }
    }

    fn cutout_request_body(&self, object_id: &str, alert_id: i64, kind_label: &str) -> Value {
        match self {
            Survey::Ztf => json!({
                "objectId": object_id,
                "candid": alert_id,
                "kind": kind_label,
            }),
            Survey::Lsst => json!({
                "diaSourceId": alert_id.to_string(),
                "kind": kind_label,
            }),
        }
    }
}

/// Fink portal page of the object an observation belongs to.
///
/// # Arguments
/// * `object_id` – `observations.object_id`: ZTF `objectId` / LSST
///   `diaObjectId`, the key Fink indexes its objects by.
/// * `survey` – The observation's survey.
pub fn observation_link(object_id: &str, survey: Survey) -> String {
    format!("{}{object_id}", survey.portal_url())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_point_to_the_survey_portal_with_the_object_id() {
        assert_eq!(
            observation_link("171264337157554278", Survey::Lsst),
            "https://lsst.fink-portal.org/171264337157554278"
        );
        assert_eq!(
            observation_link("ZTF21aaaaaaa", Survey::Ztf),
            "https://ztf.fink-portal.org/ZTF21aaaaaaa"
        );
    }
}
