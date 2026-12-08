//! Installation of the global `tracing` subscriber shared by the engine's
//! binaries (`fink-fat track`, `fink-fat-stream`).
//!
//! The filter comes from the engine
//! ([`filter_directive`]: the [`EngineConfig`]'s levels plus the
//! `--log-target TARGET=LEVEL` overrides). Events always go to a
//! daily-rotated file under the engine's `storage_path`, and optionally to
//! the terminal.

use fink_fat_engine::{engine_config::EngineConfig, logging::filter::filter_directive};
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

/// Failure to install the global subscriber (see [`init_subscriber`]).
#[derive(Debug, thiserror::Error)]
pub enum LogInitError {
    /// A `--log-target` override is malformed.
    #[error("{0}")]
    InvalidTargetOverride(String),
    /// The combined filter directive is not a valid `EnvFilter`.
    #[error(transparent)]
    Filter(#[from] tracing_subscriber::filter::ParseError),
    /// The rolling log file could not be created under `storage_path`.
    #[error(transparent)]
    Appender(#[from] tracing_appender::rolling::InitError),
    /// A global subscriber is already installed in this process.
    #[error(transparent)]
    AlreadyInitialized(#[from] tracing_subscriber::util::TryInitError),
}

/// How [`init_subscriber`] builds the subscriber, beyond what the
/// [`EngineConfig`] says.
#[derive(Debug, Clone)]
pub struct SubscriberOptions<'a> {
    /// Log file name prefix, e.g. `"fink_fat"` → `fink_fat.<date>.log`.
    pub file_prefix: &'a str,
    /// Raw `TARGET=LEVEL` overrides, merged over the configuration's
    /// `log_targets` (an override wins on the same target).
    pub target_overrides: &'a [String],
    /// Days of log files kept; `None` uses the configuration's
    /// `log_retention_days`.
    pub retention_days: Option<usize>,
    /// Whether events are also printed to the terminal (with ANSI colors).
    pub stdout: bool,
}

/// Install the process-wide `tracing` subscriber.
///
/// Logs go to `storage_path` (next to the branch-collection snapshot, so
/// logs and pipeline state travel together), rotated daily; files older
/// than the retention are deleted automatically — with daily rotation, N
/// files kept is N days retained.
///
/// # Returns
/// The guard of the background file writer: keep it alive for the whole
/// run, dropping it flushes and stops the writer.
///
/// # Errors
/// See [`LogInitError`].
pub fn init_subscriber(
    engine_config: &EngineConfig,
    options: &SubscriberOptions<'_>,
) -> Result<WorkerGuard, LogInitError> {
    let directive = filter_directive(engine_config, options.target_overrides)
        .map_err(LogInitError::InvalidTargetOverride)?;
    let filter = tracing_subscriber::EnvFilter::try_new(&directive)?;

    let retention_days = options
        .retention_days
        .unwrap_or(engine_config.log_retention_days);
    let file_appender = tracing_appender::rolling::RollingFileAppender::builder()
        .rotation(tracing_appender::rolling::Rotation::DAILY)
        .filename_prefix(options.file_prefix)
        .filename_suffix("log")
        .max_log_files(retention_days)
        .build(engine_config.storage_path())?;
    let (non_blocking_file, guard) = tracing_appender::non_blocking(file_appender);

    // Separate layers rather than one writer combining both destinations:
    // the file must never carry ANSI color escapes (they show up as garbage
    // in a plain-text log viewer), while the terminal should keep them.
    let file_layer = tracing_subscriber::fmt::layer()
        .with_target(true)
        .with_ansi(false)
        .with_writer(non_blocking_file);
    let stdout_layer = options
        .stdout
        .then(|| tracing_subscriber::fmt::layer().with_target(true));

    tracing_subscriber::registry()
        .with(filter)
        .with(stdout_layer)
        .with(file_layer)
        .try_init()?;
    Ok(guard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_malformed_override_is_reported_before_anything_is_installed() {
        let options = SubscriberOptions {
            file_prefix: "test",
            target_overrides: &["nope".to_string()],
            retention_days: None,
            stdout: false,
        };
        let err = init_subscriber(&EngineConfig::default(), &options).unwrap_err();
        assert!(matches!(err, LogInitError::InvalidTargetOverride(_)));
    }
}
