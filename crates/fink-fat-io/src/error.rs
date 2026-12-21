//! Error type of `fink-fat-io`'s files: every failure names the file it
//! concerns.
//!
//! The ephemeris, UT1 and logging modules, which also deal with the network
//! or a global subscriber, have their own errors
//! ([`EphemError`](crate::ephem::EphemError),
//! [`Ut1LoadError`](crate::ut1::Ut1LoadError),
//! [`LogInitError`](crate::logging::LogInitError)).

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::{
    engine_config::error::ConfigError,
    error::{FrameError, SnapshotError},
    seeding::intra_night::LinkPriorFileError,
};
use thiserror::Error;

/// Failure to read or write one of the engine's files.
#[derive(Debug, Error)]
pub enum IoError {
    /// The file system refused an operation on `path`.
    #[error("{path}: {source}")]
    File {
        /// File (or directory) the operation was on.
        path: Utf8PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },

    /// The snapshot at `path` failed to encode or decode.
    #[error("{path}: {source}")]
    Snapshot {
        /// Snapshot file.
        path: Utf8PathBuf,
        /// The engine's encoding error.
        #[source]
        source: SnapshotError,
    },

    /// The link-prior file at `path` failed to encode or decode.
    #[error("{path}: {source}")]
    LinkPrior {
        /// Link-prior file.
        path: Utf8PathBuf,
        /// The engine's encoding error.
        #[source]
        source: LinkPriorFileError,
    },

    /// A frame of the log at `path` failed to encode or decode.
    #[error("{path}: {source}")]
    Frame {
        /// Log file.
        path: Utf8PathBuf,
        /// The engine's encoding error.
        #[source]
        source: FrameError,
    },

    /// The engine configuration file at `path` is invalid, or so is one of
    /// its environment overrides.
    #[error("{path}: {source}")]
    Config {
        /// Configuration file.
        path: Utf8PathBuf,
        /// The engine's parsing or validation error (boxed: it is far
        /// larger than the other variants).
        #[source]
        source: Box<ConfigError>,
    },

    /// An environment override of the configuration at `path` is not valid
    /// Unicode.
    #[error("{path}: environment variable {key} is not valid Unicode")]
    NonUnicodeEnv {
        /// Configuration file the override applies to.
        path: Utf8PathBuf,
        /// Name of the variable.
        key: String,
    },
}

impl IoError {
    /// Closure wrapping a [`std::io::Error`] on `path`, for `map_err`.
    pub(crate) fn file(path: &Utf8Path) -> impl FnOnce(std::io::Error) -> Self + '_ {
        move |source| Self::File {
            path: path.to_owned(),
            source,
        }
    }

    /// Closure wrapping a [`SnapshotError`] on `path`, for `map_err`.
    pub(crate) fn snapshot(path: &Utf8Path) -> impl FnOnce(SnapshotError) -> Self + '_ {
        move |source| Self::Snapshot {
            path: path.to_owned(),
            source,
        }
    }

    /// Closure wrapping a [`LinkPriorFileError`] on `path`, for `map_err`.
    pub(crate) fn link_prior(path: &Utf8Path) -> impl FnOnce(LinkPriorFileError) -> Self + '_ {
        move |source| Self::LinkPrior {
            path: path.to_owned(),
            source,
        }
    }

    /// Closure wrapping a [`FrameError`] on `path`, for `map_err`.
    pub(crate) fn frame(path: &Utf8Path) -> impl FnOnce(FrameError) -> Self + '_ {
        move |source| Self::Frame {
            path: path.to_owned(),
            source,
        }
    }
}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, IoError>;
