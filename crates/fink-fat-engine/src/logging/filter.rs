//! The `tracing` filter of the engine's binaries (`fink-fat track`,
//! `fink-fat-stream`), as an `EnvFilter` directive string.
//!
//! The directive is built from the [`EngineConfig`]'s `log_level` /
//! `log_targets`, plus per-target overrides from the command line
//! (`--log-target TARGET=LEVEL`, see [`parse_log_target_override`]).
//! Installing the subscriber (terminal, daily-rotated files) is
//! `fink_fat_io::logging::init_subscriber`'s job.

use crate::{
    engine_config::{EngineConfig, log_level::LogLevel},
    logging::registry::build_env_filter_directive,
};

/// Parse one `--log-target TARGET=LEVEL` argument into `(target, level)`.
///
/// # Errors
/// A human-readable message when the `=` is missing or the level unknown.
pub fn parse_log_target_override(arg: &str) -> Result<(String, LogLevel), String> {
    let (target, level) = arg
        .split_once('=')
        .ok_or_else(|| format!("invalid --log-target {arg:?}, expected TARGET=LEVEL"))?;
    let level: LogLevel = level
        .parse()
        .map_err(|e| format!("invalid --log-target {arg:?}: {e}"))?;
    Ok((target.to_string(), level))
}

/// `EnvFilter` directive of `engine_config`'s levels with `overrides` merged
/// over its `log_targets` (an override wins on the same target).
///
/// # Arguments
/// * `engine_config` – Supplies `log_level` and `log_targets`.
/// * `overrides` – Raw `TARGET=LEVEL` arguments.
///
/// # Errors
/// The message of [`parse_log_target_override`] for a malformed override.
pub fn filter_directive(
    engine_config: &EngineConfig,
    overrides: &[String],
) -> Result<String, String> {
    let mut log_targets = engine_config.log_targets.clone();
    for arg in overrides {
        let (target, level) = parse_log_target_override(arg)?;
        log_targets.insert(target, level);
    }
    Ok(build_env_filter_directive(
        engine_config.log_level,
        &log_targets,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_log_target_override_accepts_target_equals_level() {
        assert_eq!(
            parse_log_target_override("propagation=trace").unwrap(),
            ("propagation".to_string(), LogLevel::Trace)
        );
    }

    #[test]
    fn parse_log_target_override_rejects_malformed_input() {
        assert!(parse_log_target_override("propagation").is_err());
        assert!(parse_log_target_override("propagation=verbose").is_err());
    }

    #[test]
    fn overrides_win_over_the_configuration() {
        let mut config = EngineConfig::default();
        config.log_level = LogLevel::Warn;
        config
            .log_targets
            .insert("update".to_string(), LogLevel::Info);
        let directive = filter_directive(&config, &["update=trace".to_string()]).unwrap();
        assert_eq!(directive, "warn,update=trace");
    }

    #[test]
    fn a_malformed_override_is_reported() {
        assert!(filter_directive(&EngineConfig::default(), &["nope".to_string()]).is_err());
    }
}
