//! Error type of the streaming driver.

use camino::Utf8PathBuf;
use fink_fat_engine::{
    engine_config::error::ConfigError, error::EngineError, logging::subscriber::LogInitError,
};
use photom::{
    io::lsst_alert::LsstAlertError,
    observation_dataset::{ObsDatasetError, ObsId},
};
use polars::error::PolarsError;
use thiserror::Error;

/// Everything that can stop the streaming driver.
///
/// Per-alert problems (quality cuts, unconvertible alerts, duplicates) are
/// *not* errors: they are counted and logged (see
/// [`Rejection`](crate::ingest::Rejection)). An error here means the driver
/// cannot go on safely.
#[derive(Debug, Error)]
pub enum StreamError {
    /// The tracking engine failed (night refused, discovery, snapshot, log).
    #[error(transparent)]
    Engine(#[from] EngineError),

    /// The engine configuration is invalid.
    #[error(transparent)]
    EngineConfig(#[from] ConfigError),

    /// The night's observation dataset rejected an insertion.
    #[error(transparent)]
    ObsDataset(#[from] ObsDatasetError),

    /// An observation id reached tonight's dataset twice. The ingestion step
    /// deduplicates alerts, so this signals a bug, not bad input.
    #[error("observation {0} is already in tonight's dataset")]
    DuplicateObservation(ObsId),

    /// An alert's `visit` does not encode a valid observing night.
    #[error(transparent)]
    Alert(#[from] LsstAlertError),

    /// The replay dump could not be read.
    #[error(transparent)]
    Polars(#[from] PolarsError),

    /// Filesystem error (storage directory, legacy logs).
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// The engine's state files (snapshot, archive log) or the driver's own
    /// logs (journal, SQL outbox) could not be read or written.
    #[error(transparent)]
    File(#[from] fink_fat_io::IoError),

    /// The stream configuration file could not be read or parsed.
    #[error("stream configuration {path}: {message}")]
    Config {
        /// Path of the configuration file.
        path: Utf8PathBuf,
        /// What went wrong.
        message: String,
    },

    /// The alert source failed beyond recovery: the Kafka consumer could
    /// not be created or subscribed. (Transient broker trouble is not an
    /// error: librdkafka retries, and the source logs and goes on.)
    #[error("alert source: {0}")]
    Source(String),

    /// A log written by an older driver, in a format this one cannot read,
    /// still holds entries (see [`crate::log_format`]).
    #[error(
        "{legacy} was written by an older fink-fat-stream in a format this version cannot \
         read, and is not empty. Finish it with the version that wrote it (close the night / \
         flush the outbox), then delete it; this version writes {current}"
    )]
    LegacyLog {
        /// The legacy log.
        legacy: Utf8PathBuf,
        /// The current-format log it is the predecessor of.
        current: Utf8PathBuf,
    },

    /// The logging subscriber could not be installed.
    #[error(transparent)]
    Logging(#[from] LogInitError),
}

/// `Result` with [`StreamError`].
pub type Result<T> = std::result::Result<T, StreamError>;
