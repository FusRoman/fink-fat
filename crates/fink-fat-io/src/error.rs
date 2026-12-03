//! Error type of `fink-fat-io`: every failure names the file it concerns.

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::error::{FrameError, SnapshotError};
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

    /// A frame of the log at `path` failed to encode or decode.
    #[error("{path}: {source}")]
    Frame {
        /// Log file.
        path: Utf8PathBuf,
        /// The engine's encoding error.
        #[source]
        source: FrameError,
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
