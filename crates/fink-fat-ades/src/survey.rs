//! [`Survey`]: which real-time alert survey an observation comes from.
//!
//! Stored in the `observations.survey` column and shared by every writer
//! and reader of that table — the streaming pipeline (from its
//! configuration), the `fink-fat convert` batch path (from the MPC
//! observatory code, [`Survey::from_code_obs`]) and the explorer — so the
//! surveys, their codes and their SQL spelling exist once.
//!
//! The two surveys name their identifiers differently; `observations`
//! stores both under survey-neutral columns:
//!
//! | Column | ZTF | LSST | Role |
//! |--------|-----|------|------|
//! | `id` | `candid` | `diaSourceId` | the source: fink-fat's processing key |
//! | `object_id` | `objectId` | `diaObjectId` | the object: Fink's index, the bridge to Fink only |

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// A real-time alert survey. Serialized (YAML, JSON) and stored in SQL as
/// its upper-case name, see [`Survey::as_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum Survey {
    /// Zwicky Transient Facility, Palomar (MPC code `I41`).
    Ztf,
    /// Rubin Observatory's Legacy Survey of Space and Time (MPC code `X05`).
    Lsst,
}

/// A string that names no [`Survey`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown survey `{0}` (expected `ZTF` or `LSST`)")]
pub struct UnknownSurvey(pub String);

impl Survey {
    /// The name stored in `observations.survey`: `"ZTF"` or `"LSST"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ztf => "ZTF",
            Self::Lsst => "LSST",
        }
    }

    /// The MPC observatory code of the survey's telescope.
    pub fn mpc_code(self) -> &'static str {
        match self {
            Self::Ztf => "I41",
            Self::Lsst => "X05",
        }
    }

    /// The survey whose telescope has MPC observatory code `code`, if any.
    ///
    /// # Arguments
    /// * `code` – An MPC observatory code (`observations.mpc_code_obs`).
    pub fn from_code_obs(code: &str) -> Option<Self> {
        [Self::Ztf, Self::Lsst]
            .into_iter()
            .find(|survey| survey.mpc_code() == code)
    }
}

impl fmt::Display for Survey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Survey {
    type Err = UnknownSurvey;

    /// Parse the [`Survey::as_str`] spelling (an `observations.survey`
    /// value).
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        [Self::Ztf, Self::Lsst]
            .into_iter()
            .find(|survey| survey.as_str() == name)
            .ok_or_else(|| UnknownSurvey(name.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpc_codes_map_to_surveys() {
        assert_eq!(Survey::from_code_obs("I41"), Some(Survey::Ztf));
        assert_eq!(Survey::from_code_obs("X05"), Some(Survey::Lsst));
        assert_eq!(Survey::from_code_obs("500"), None);
    }

    #[test]
    fn the_sql_name_round_trips() {
        for survey in [Survey::Ztf, Survey::Lsst] {
            assert_eq!(survey.as_str().parse::<Survey>(), Ok(survey));
            assert_eq!(survey.to_string(), survey.as_str());
        }
        assert_eq!(
            "lsst".parse::<Survey>(),
            Err(UnknownSurvey("lsst".to_string()))
        );
    }

    #[test]
    fn yaml_uses_the_upper_case_name() {
        assert_eq!(
            serde_yaml::from_str::<Survey>("LSST").unwrap(),
            Survey::Lsst
        );
        assert_eq!(serde_yaml::to_string(&Survey::Ztf).unwrap().trim(), "ZTF");
        assert!(serde_yaml::from_str::<Survey>("lsst").is_err());
    }
}
