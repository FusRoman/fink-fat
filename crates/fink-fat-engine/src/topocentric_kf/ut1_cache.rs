//! UT1 (Earth orientation) data of the JPL, kept on disk.
//!
//! The observer's position needs UT1, whose difference with atomic time is
//! measured and published by the JPL as EOP2 files. They are read once, when
//! an [`EphemState`](super::observer_state::EphemState) is built, so a process
//! that could only download them would not start while the JPL is
//! unreachable. [`load`] therefore keeps the last good file:
//!
//! 1. a copy younger than [`FRESH_AGE`] is used as it is, without any network;
//! 2. otherwise the file is downloaded ([`DOWNLOAD_ATTEMPTS`] times at most),
//!    checked, stored, and used;
//! 3. if that fails, an older copy is used, with a warning giving its age;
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
//!
//! # Where
//!
//! In `<user cache directory>/fink_fat/eop2/`, next to the JPL ephemeris that
//! `outfit` caches there. A copy is replaced by a rename, so that processes
//! starting together never read half a file, and only by a complete one.

use std::{
    fs, io,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, SystemTime},
};

use camino::{Utf8Path, Utf8PathBuf};
use directories::BaseDirs;
use hifitime::{HifitimeError, ut1::Ut1Provider};
use thiserror::Error;

/// Directory of the JPL's EOP2 files.
const JPL_URL: &str = "https://eop2-external.jpl.nasa.gov/eop2";

/// Age below which a copy is used without asking the JPL (which publishes
/// about one file a day).
pub const FRESH_AGE: Duration = Duration::from_secs(24 * 3600);

/// Age from which using a copy deserves attention: its predictions, about
/// three months long, are about to end.
pub const OLD_AGE: Duration = Duration::from_secs(60 * 24 * 3600);

/// Downloads tried before an older copy is used.
pub const DOWNLOAD_ATTEMPTS: u32 = 3;

/// Longest download (the file is 4 MB).
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);

/// Wait between two downloads.
const RETRY_DELAY: Duration = Duration::from_secs(5);

/// Line ending the data of an EOP2 file.
const END_MARKER: &str = "$END";

/// Why UT1 data could not be read, stored or downloaded.
#[derive(Debug, Error)]
pub enum Ut1Error {
    /// The download failed.
    #[error("cannot download the UT1 data from {url}: {source}")]
    Download {
        /// Address of the file.
        url: String,
        /// Transport error, or HTTP status.
        source: Box<ureq::Error>,
    },
    /// A line of the file is not valid.
    #[error("invalid UT1 data: {0}")]
    Invalid(HifitimeError),
    /// The file is cut, or is not an EOP2 file at all (an HTML page, say).
    #[error("incomplete UT1 data: {0}")]
    Incomplete(&'static str),
    /// The copy could not be read or written.
    #[error("UT1 data copy {path}: {source}")]
    Copy {
        /// File of the cache.
        path: Utf8PathBuf,
        /// Error of the file system.
        source: io::Error,
    },
}

/// A copy found on disk, already checked.
struct Copy {
    provider: Ut1Provider,
    /// `None` when the file system does not tell, or tells a date to come.
    age: Option<Duration>,
}

impl Copy {
    /// Whether it can be used without asking the JPL.
    fn is_fresh(&self) -> bool {
        self.age.is_some_and(|age| age < FRESH_AGE)
    }
}

/// Loads the UT1 data of an EOP2 file: from its copy on disk, or from the JPL
/// (see the [module doc](self)).
///
/// # Arguments
///
/// * `version` — name of the file, e.g. `latest_eop2.long`.
///
/// # Errors
///
/// The error of the last download, when there is no usable copy either.
pub fn load(version: &str) -> Result<Ut1Provider, Ut1Error> {
    let copy = copy_path(version);
    if copy.is_none() {
        tracing::warn!("no user cache directory: the UT1 data will not be kept");
    }
    load_with(
        copy.as_deref(),
        SystemTime::now(),
        || download(version),
        thread::sleep,
    )
}

/// [`load`], with its environment given.
///
/// # Arguments
///
/// * `path` — file of the copy; `None` to keep none.
/// * `now` — current time, to which the date of the copy is compared.
/// * `download` — fetches the content of the file.
/// * `sleep` — waits between two downloads.
fn load_with(
    path: Option<&Utf8Path>,
    now: SystemTime,
    download: impl FnMut() -> Result<String, Ut1Error>,
    sleep: impl FnMut(Duration),
) -> Result<Ut1Provider, Ut1Error> {
    let copy = path.and_then(|path| read_copy(path, now));
    if let Some(copy) = copy.as_ref().filter(|copy| copy.is_fresh()) {
        tracing::debug!(age = ?copy.age, "UT1 data read from its copy");
        return Ok(copy.provider.clone());
    }
    let error = match download_checked(download, sleep) {
        Ok((content, provider)) => {
            if let Some(path) = path {
                store(path, &content);
            }
            return Ok(provider);
        }
        Err(error) => error,
    };
    match copy {
        Some(copy) => {
            warn_about(&copy, &error);
            Ok(copy.provider)
        }
        None => Err(error),
    }
}

/// Says that an older copy is used (the JPL being unreachable).
fn warn_about(copy: &Copy, error: &Ut1Error) {
    let days = copy.age.map(|age| age.as_secs() / (24 * 3600));
    if copy.age.is_some_and(|age| age >= OLD_AGE) {
        tracing::warn!(%error, ?days, "VERY OLD UT1 data used, its predictions are about to end");
    } else {
        tracing::warn!(%error, ?days, "older UT1 data used");
    }
}

/// Downloads the file until a complete one is received.
///
/// # Returns
///
/// Its content, and the same parsed.
///
/// # Errors
///
/// The error of the last of [`DOWNLOAD_ATTEMPTS`].
fn download_checked(
    mut download: impl FnMut() -> Result<String, Ut1Error>,
    mut sleep: impl FnMut(Duration),
) -> Result<(String, Ut1Provider), Ut1Error> {
    let mut attempt = 1;
    loop {
        let outcome = download().and_then(|content| {
            let provider = parse(&content)?;
            Ok((content, provider))
        });
        match outcome {
            Err(error) if attempt < DOWNLOAD_ATTEMPTS => {
                tracing::warn!(%error, attempt, "UT1 data download failed, retried");
                attempt += 1;
                sleep(RETRY_DELAY);
            }
            outcome => return outcome,
        }
    }
}

/// Parses an EOP2 file, refusing an incomplete one.
///
/// [`Ut1Provider::from_eop_data`] accepts any text: without a data section it
/// returns no record, and a cut file returns the records before the cut.
fn parse(content: &str) -> Result<Ut1Provider, Ut1Error> {
    if !content.lines().any(|line| line.trim() == END_MARKER) {
        return Err(Ut1Error::Incomplete("no end marker"));
    }
    let provider = Ut1Provider::from_eop_data(content.to_owned()).map_err(Ut1Error::Invalid)?;
    if provider.as_slice().is_empty() {
        return Err(Ut1Error::Incomplete("no record"));
    }
    Ok(provider)
}

/// File of the copy of an EOP2 file; `None` without a user cache directory.
fn copy_path(version: &str) -> Option<Utf8PathBuf> {
    let directories = BaseDirs::new()?;
    let cache = Utf8Path::from_path(directories.cache_dir())?;
    Some(cache.join("fink_fat").join("eop2").join(file_name(version)))
}

/// File name of a version, which comes from the configuration: it must not
/// lead out of the directory.
fn file_name(version: &str) -> String {
    version.replace(['/', '\\'], "_")
}

/// Reads a copy; one that is absent, unreadable or incomplete is no copy.
fn read_copy(path: &Utf8Path, now: SystemTime) -> Option<Copy> {
    let content = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        Err(error) => {
            tracing::warn!(%error, %path, "UT1 data copy unreadable, ignored");
            return None;
        }
    };
    let provider = match parse(&content) {
        Ok(provider) => provider,
        Err(error) => {
            tracing::warn!(%error, %path, "UT1 data copy ignored");
            return None;
        }
    };
    let age = fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| now.duration_since(modified).ok());
    Some(Copy { provider, age })
}

/// Stores a copy. A failure is only reported: the data is in memory.
fn store(path: &Utf8Path, content: &str) {
    if let Err(error) = replace(path, content) {
        tracing::warn!(%error, "the UT1 data is not kept");
    }
}

/// Replaces a file by a rename: a reader sees the old content, or the new one.
fn replace(path: &Utf8Path, content: &str) -> Result<(), Ut1Error> {
    /// Distinguishes the writers of one process.
    static WRITERS: AtomicU64 = AtomicU64::new(0);

    let copy_error = |source| Ut1Error::Copy {
        path: path.to_owned(),
        source,
    };
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory).map_err(copy_error)?;
    }
    let writer = WRITERS.fetch_add(1, Ordering::Relaxed);
    let temporary = Utf8PathBuf::from(format!("{path}.{}-{writer}.tmp", std::process::id()));
    let outcome = fs::write(&temporary, content).and_then(|()| fs::rename(&temporary, path));
    if outcome.is_err() {
        // Best effort: the error that matters is the first one.
        let _ = fs::remove_file(&temporary);
    }
    outcome.map_err(copy_error)
}

/// Downloads an EOP2 file from the JPL.
fn download(version: &str) -> Result<String, Ut1Error> {
    let url = format!("{JPL_URL}/{version}");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(DOWNLOAD_TIMEOUT))
        .build()
        .into();
    agent
        .get(&url)
        .call()
        .and_then(|response| response.into_body().read_to_string())
        .map_err(|source| Ut1Error::Download {
            url,
            source: Box::new(source),
        })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use tempfile::TempDir;

    use super::*;

    const DAY: Duration = Duration::from_secs(24 * 3600);

    /// An EOP2 file whose single record holds `milliseconds`.
    fn eop2(milliseconds: f64) -> String {
        format!(" $  header\n EOP2=\n 61459.0, 121.9540, 460.8977, {milliseconds}, 0.0,\n $END\n")
    }

    /// The value held by a provider built from [`eop2`].
    fn value(provider: &Ut1Provider) -> f64 {
        provider.as_slice()[0].delta_tai_minus_ut1.to_seconds() * 1e3
    }

    fn failure() -> Ut1Error {
        Ut1Error::Incomplete("test failure")
    }

    /// A cache directory, whose copy (if any) holds 1 ms.
    struct Cache {
        _directory: TempDir,
        path: Utf8PathBuf,
    }

    impl Cache {
        fn empty() -> Self {
            let directory = TempDir::new().unwrap();
            let root = Utf8Path::from_path(directory.path()).unwrap();
            let path = root.join("eop2").join("latest_eop2.long");
            Self {
                _directory: directory,
                path,
            }
        }

        fn with(content: &str) -> Self {
            let cache = Self::empty();
            replace(&cache.path, content).unwrap();
            cache
        }

        /// Loads with a copy of the given age; the downloads return
        /// `answers` in turn.
        ///
        /// # Returns
        ///
        /// The outcome, and the number of downloads and of waits.
        fn load(
            &self,
            age: Duration,
            answers: Vec<Result<String, Ut1Error>>,
        ) -> (Result<Ut1Provider, Ut1Error>, usize, usize) {
            let now = match fs::metadata(&self.path) {
                Ok(metadata) => metadata.modified().unwrap() + age,
                Err(_) => SystemTime::now(),
            };
            let (downloads, waits) = (RefCell::new(0), RefCell::new(0));
            let mut answers = answers.into_iter();
            let outcome = load_with(
                Some(&self.path),
                now,
                || {
                    *downloads.borrow_mut() += 1;
                    answers.next().expect("one download too many")
                },
                |_| *waits.borrow_mut() += 1,
            );
            (outcome, downloads.into_inner(), waits.into_inner())
        }

        fn content(&self) -> String {
            fs::read_to_string(&self.path).unwrap()
        }

        /// Names of the files next to the copy, itself included.
        fn files(&self) -> Vec<String> {
            fs::read_dir(self.path.parent().unwrap())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect()
        }
    }

    #[test]
    fn a_fresh_copy_needs_no_network() {
        let cache = Cache::with(&eop2(1.0));
        let (outcome, downloads, _) = cache.load(DAY / 2, Vec::new());
        assert_eq!((value(&outcome.unwrap()), downloads), (1.0, 0));
    }

    #[test]
    fn an_older_copy_is_replaced() {
        let cache = Cache::with(&eop2(1.0));
        let (outcome, downloads, _) = cache.load(2 * DAY, vec![Ok(eop2(2.0))]);
        assert_eq!((value(&outcome.unwrap()), downloads), (2.0, 1));
        assert_eq!(cache.content(), eop2(2.0));
        assert_eq!(cache.files(), ["latest_eop2.long"]);
    }

    #[test]
    fn the_first_download_is_kept() {
        let cache = Cache::empty();
        let (outcome, ..) = cache.load(Duration::ZERO, vec![Ok(eop2(2.0))]);
        assert_eq!(value(&outcome.unwrap()), 2.0);
        assert_eq!(cache.content(), eop2(2.0));
    }

    #[test]
    fn a_failed_download_is_retried() {
        let cache = Cache::empty();
        let answers = vec![Err(failure()), Err(failure()), Ok(eop2(2.0))];
        let (outcome, downloads, waits) = cache.load(Duration::ZERO, answers);
        assert_eq!(value(&outcome.unwrap()), 2.0);
        assert_eq!((downloads, waits), (3, 2));
    }

    #[test]
    fn an_unreachable_jpl_falls_back_to_any_copy() {
        for age in [2 * DAY, 100 * DAY] {
            let cache = Cache::with(&eop2(1.0));
            let answers = (0..DOWNLOAD_ATTEMPTS).map(|_| Err(failure())).collect();
            let (outcome, downloads, _) = cache.load(age, answers);
            assert_eq!(value(&outcome.unwrap()), 1.0);
            assert_eq!(downloads, DOWNLOAD_ATTEMPTS as usize);
            assert_eq!(cache.content(), eop2(1.0));
        }
    }

    #[test]
    fn an_unreachable_jpl_without_copy_is_an_error() {
        let cache = Cache::empty();
        let answers = (0..DOWNLOAD_ATTEMPTS).map(|_| Err(failure())).collect();
        let (outcome, ..) = cache.load(Duration::ZERO, answers);
        assert!(matches!(outcome, Err(Ut1Error::Incomplete(_))));
    }

    #[test]
    fn an_incomplete_answer_never_replaces_a_copy() {
        let cut = eop2(2.0).replace(" $END\n", "");
        let garbled = eop2(2.0).replace("61459.0", "x");
        for answer in [
            "<html>maintenance</html>",
            cut.as_str(),
            garbled.as_str(),
            "",
            "$END",
        ] {
            let cache = Cache::with(&eop2(1.0));
            let answers = (0..DOWNLOAD_ATTEMPTS)
                .map(|_| Ok(answer.to_owned()))
                .collect();
            let (outcome, ..) = cache.load(2 * DAY, answers);
            assert_eq!(value(&outcome.unwrap()), 1.0, "{answer:?}");
            assert_eq!(cache.content(), eop2(1.0), "{answer:?}");
        }
    }

    #[test]
    fn an_unusable_copy_is_no_copy() {
        for content in ["", "garbage", " EOP2=\n 61459.0, 0.0, 0.0, 1.0,\n"] {
            let cache = Cache::with(content);
            let (outcome, downloads, _) = cache.load(Duration::ZERO, vec![Ok(eop2(2.0))]);
            assert_eq!(
                (value(&outcome.unwrap()), downloads),
                (2.0, 1),
                "{content:?}"
            );
        }
    }

    #[test]
    fn a_copy_from_the_future_is_not_fresh() {
        let cache = Cache::with(&eop2(1.0));
        let before = fs::metadata(&cache.path).unwrap().modified().unwrap() - DAY;
        let outcome = load_with(Some(&cache.path), before, || Ok(eop2(2.0)), |_| ());
        assert_eq!(value(&outcome.unwrap()), 2.0);
    }

    #[test]
    fn data_that_cannot_be_kept_is_used_all_the_same() {
        let cache = Cache::with("a file where a directory is needed");
        let impossible = cache.path.join("latest_eop2.long");
        for path in [Some(impossible.as_path()), None] {
            let outcome = load_with(path, SystemTime::now(), || Ok(eop2(2.0)), |_| ());
            assert_eq!(value(&outcome.unwrap()), 2.0);
        }
    }

    #[test]
    fn a_version_stays_in_the_cache_directory() {
        assert_eq!(file_name("latest_eop2.long"), "latest_eop2.long");
        assert_eq!(file_name("../../etc/x\\y"), ".._.._etc_x_y");
    }
}
