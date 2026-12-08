//! The engine configuration file, overlaid by the process environment.
//!
//! Parsing, merging and validation are the engine's
//! ([`EngineConfig::from_yaml_and_env`]); this module only reads the file
//! and the `FINK_FAT__*` variables of the process.

use std::ffi::OsString;

use camino::Utf8Path;
use fink_fat_engine::engine_config::EngineConfig;

use crate::error::{IoError, Result};

/// Load and validate the [`EngineConfig`] of the YAML file at `path`,
/// overlaid by the `FINK_FAT__*` environment variables (e.g.
/// `FINK_FAT__PAIRS__MAX_DT=0.05`, see [`EngineConfig::from_yaml_and_env`]).
///
/// This is the single entry point for configuration loading in binaries.
///
/// # Errors
/// [`IoError::File`] when the file cannot be read, [`IoError::Config`] when
/// it (or an override) does not parse or validate,
/// [`IoError::NonUnicodeEnv`] when a `FINK_FAT__*` variable is not valid
/// Unicode.
pub fn load_engine_config(path: &Utf8Path) -> Result<EngineConfig> {
    let yaml = std::fs::read_to_string(path).map_err(IoError::file(path))?;
    let env = env_overrides(std::env::vars_os(), path)?;
    EngineConfig::from_yaml_and_env(&yaml, env).map_err(|source| IoError::Config {
        path: path.to_owned(),
        source: Box::new(source),
    })
}

/// The configuration overrides among `vars`: the variables whose name starts
/// with `FINK_FAT__` (case-insensitively).
///
/// A variable whose name is not valid Unicode cannot be an override and is
/// skipped; an override whose value is not valid Unicode is an error.
///
/// # Arguments
/// * `vars` – The process environment.
/// * `path` – Configuration file, for the error.
///
/// # Errors
/// [`IoError::NonUnicodeEnv`].
fn env_overrides(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
    path: &Utf8Path,
) -> Result<Vec<(String, String)>> {
    let prefix = format!(
        "{}{}",
        EngineConfig::ENV_PREFIX,
        EngineConfig::ENV_SEPARATOR
    )
    .to_lowercase();
    let mut overrides = Vec::new();
    for (key, value) in vars {
        let Ok(key) = key.into_string() else {
            continue;
        };
        if !key.to_lowercase().starts_with(&prefix) {
            continue;
        }
        let value = value.into_string().map_err(|_| IoError::NonUnicodeEnv {
            path: path.to_owned(),
            key: key.clone(),
        })?;
        overrides.push((key, value));
    }
    Ok(overrides)
}

#[cfg(test)]
mod tests {
    use camino::Utf8PathBuf;
    use tempfile::TempDir;

    use super::*;

    /// A configuration file holding `yaml`, in its own directory.
    fn config_file(yaml: &str) -> (TempDir, Utf8PathBuf) {
        let dir = TempDir::new().unwrap();
        let path = Utf8Path::from_path(dir.path())
            .unwrap()
            .join("engine_config.yaml");
        std::fs::write(&path, yaml).unwrap();
        (dir, path)
    }

    fn os(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs
            .iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v)))
            .collect()
    }

    #[test]
    fn a_valid_file_loads() {
        let (_dir, path) = config_file("version: 1\nhealpix_depth: 7\n");
        let config = load_engine_config(&path).unwrap();
        assert_eq!(config.healpix_depth, 7);
    }

    #[test]
    fn a_missing_file_names_its_path() {
        let path = Utf8PathBuf::from("/nonexistent/engine_config.yaml");
        match load_engine_config(&path).unwrap_err() {
            IoError::File { path: p, .. } => assert_eq!(p, path),
            other => panic!("expected IoError::File, got {other:?}"),
        }
    }

    #[test]
    fn an_invalid_file_names_its_path() {
        let (_dir, path) = config_file("version: 1\nnot_a_key: 3\n");
        match load_engine_config(&path).unwrap_err() {
            IoError::Config { path: p, .. } => assert_eq!(p, path),
            other => panic!("expected IoError::Config, got {other:?}"),
        }
    }

    #[test]
    fn only_prefixed_variables_are_overrides() {
        let vars = os(&[
            ("FINK_FAT__PAIRS__MAX_DT", "0.05"),
            ("fink_fat__healpix_depth", "6"),
            ("FINK_FAT_OTHER", "x"),
            ("PATH", "/usr/bin"),
        ]);
        let overrides = env_overrides(vars, Utf8Path::new("c.yaml")).unwrap();
        assert_eq!(
            overrides,
            [
                ("FINK_FAT__PAIRS__MAX_DT".to_string(), "0.05".to_string()),
                ("fink_fat__healpix_depth".to_string(), "6".to_string()),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_non_unicode_override_is_an_error_but_other_variables_are_skipped() {
        use std::os::unix::ffi::OsStringExt;

        let bad = || OsString::from_vec(vec![0xff, 0xfe]);
        let skipped = vec![
            (bad(), OsString::from("1")),
            (OsString::from("OTHER"), bad()),
        ];
        assert!(
            env_overrides(skipped, Utf8Path::new("c.yaml"))
                .unwrap()
                .is_empty()
        );

        let refused = vec![(OsString::from("FINK_FAT__HEALPIX_DEPTH"), bad())];
        assert!(matches!(
            env_overrides(refused, Utf8Path::new("c.yaml")),
            Err(IoError::NonUnicodeEnv { key, .. }) if key == "FINK_FAT__HEALPIX_DEPTH"
        ));
    }
}
