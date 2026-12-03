//! UT1 (Earth orientation) data of the JPL: parsing and freshness policy.
//!
//! The observer's position needs UT1, whose difference with atomic time is
//! measured and published by the JPL as EOP2 files. This module holds what
//! needs no file nor network:
//!
//! * [`parse`] checks a downloaded or cached file and builds its
//!   [`Ut1Provider`], refusing an incomplete one;
//! * [`Freshness`] says how a kept copy of a given age may be used.
//!
//! Downloading the file, keeping a copy of it and retrying is
//! `fink_fat_io::ut1`'s job, following this policy:
//!
//! 1. a [`Freshness::Fresh`] copy is used as it is, without any network;
//! 2. otherwise the file is downloaded, checked with [`parse`], stored, and
//!    used;
//! 3. if that fails, an older copy is used, with a warning that is louder
//!    for a [`Freshness::Old`] one;
//! 4. without any copy, loading fails.
//!
//! # Why an old copy is good enough
//!
//! EOP2 files hold about three months of predictions, and
//! [`Ut1Provider`] holds the last value after them. UT1 drifts by about 1 ms
//! per day at most, during which the Earth's surface turns by less than
//! 0.5 m: even months of it stay far below the astrometric errors of the
//! alerts. Copies older than [`OLD_AGE`], whose predictions are about to
//! end, are only reported more loudly.

use std::time::Duration;

use hifitime::{HifitimeError, ut1::Ut1Provider};
use thiserror::Error;

/// EOP2 file used when the configuration names none.
pub const DEFAULT_VERSION: &str = "latest_eop2.long";

/// Age below which a copy is used without asking the JPL (which publishes
/// about one file a day).
pub const FRESH_AGE: Duration = Duration::from_secs(24 * 3600);

/// Age from which using a copy deserves attention: its predictions, about
/// three months long, are about to end.
pub const OLD_AGE: Duration = Duration::from_secs(60 * 24 * 3600);

/// Line ending the data of an EOP2 file.
const END_MARKER: &str = "$END";

/// Why the text of an EOP2 file is not usable UT1 data.
#[derive(Debug, Error)]
pub enum Ut1Error {
    /// A line of the file is not valid.
    #[error("invalid UT1 data: {0}")]
    Invalid(HifitimeError),
    /// The file is cut, or is not an EOP2 file at all (an HTML page, say).
    #[error("incomplete UT1 data: {0}")]
    Incomplete(&'static str),
}

/// Parses an EOP2 file, refusing an incomplete one.
///
/// [`Ut1Provider::from_eop_data`] accepts any text: without a data section it
/// returns no record, and a cut file returns the records before the cut.
///
/// # Errors
/// [`Ut1Error::Incomplete`] without the end marker or without any record,
/// [`Ut1Error::Invalid`] for a malformed record.
pub fn parse(content: &str) -> Result<Ut1Provider, Ut1Error> {
    if !content.lines().any(|line| line.trim() == END_MARKER) {
        return Err(Ut1Error::Incomplete("no end marker"));
    }
    let provider = Ut1Provider::from_eop_data(content.to_owned()).map_err(Ut1Error::Invalid)?;
    if provider.as_slice().is_empty() {
        return Err(Ut1Error::Incomplete("no record"));
    }
    Ok(provider)
}

/// How a kept copy of an EOP2 file may be used, given its age.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Freshness {
    /// Younger than [`FRESH_AGE`]: used without asking the JPL.
    Fresh,
    /// Older, or of unknown age: replaced by a download when the JPL
    /// answers, used otherwise.
    Stale,
    /// At least [`OLD_AGE`]: like [`Self::Stale`], but its use is reported
    /// loudly, its predictions being about to end.
    Old,
}

impl Freshness {
    /// Freshness of a copy.
    ///
    /// # Arguments
    /// * `age` – Time since the copy was written; `None` when the file
    ///   system does not tell, or tells a date to come.
    pub fn of(age: Option<Duration>) -> Self {
        match age {
            Some(age) if age < FRESH_AGE => Self::Fresh,
            Some(age) if age >= OLD_AGE => Self::Old,
            _ => Self::Stale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: Duration = Duration::from_secs(24 * 3600);

    /// An EOP2 file whose single record holds `milliseconds`.
    fn eop2(milliseconds: f64) -> String {
        format!(" $  header\n EOP2=\n 61459.0, 121.9540, 460.8977, {milliseconds}, 0.0,\n $END\n")
    }

    #[test]
    fn a_complete_file_is_parsed() {
        let provider = parse(&eop2(1.5)).unwrap();
        let value = provider.as_slice()[0].delta_tai_minus_ut1.to_seconds() * 1e3;
        assert_eq!(value, 1.5);
    }

    #[test]
    fn an_incomplete_file_is_refused() {
        let cut = eop2(2.0).replace(" $END\n", "");
        for content in ["<html>maintenance</html>", cut.as_str(), "", "$END"] {
            assert!(
                matches!(parse(content), Err(Ut1Error::Incomplete(_))),
                "{content:?}"
            );
        }
    }

    #[test]
    fn a_malformed_record_is_refused() {
        let garbled = eop2(2.0).replace("61459.0", "x");
        assert!(parse(&garbled).is_err());
    }

    #[test]
    fn freshness_follows_the_age_of_the_copy() {
        assert_eq!(Freshness::of(Some(Duration::ZERO)), Freshness::Fresh);
        assert_eq!(Freshness::of(Some(DAY / 2)), Freshness::Fresh);
        assert_eq!(Freshness::of(Some(DAY)), Freshness::Stale);
        assert_eq!(Freshness::of(Some(59 * DAY)), Freshness::Stale);
        assert_eq!(Freshness::of(Some(60 * DAY)), Freshness::Old);
        assert_eq!(Freshness::of(None), Freshness::Stale);
    }
}
