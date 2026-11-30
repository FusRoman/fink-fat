//! `fink-fat config check`: validate configuration files without running
//! anything.
//!
//! Each file goes through the loader its subcommand uses in production
//! ([`load_configs`] for `stream`, the engine's own for `track` and the
//! explorer), so a file that passes is one the pipeline accepts. Nothing is
//! contacted: no Kafka broker, no database, no ephemeris download.
//!
//! # Defaulted parameters
//!
//! Every engine parameter has a default, so an engine file written for an
//! older fink-fat stays valid when a parameter is added: the new one silently
//! takes its default. The check therefore lists the parameters of the
//! effective configuration that the file does not set ([`defaulted`]). They
//! do not make the file invalid. Stream files are not concerned: leaving
//! their sections out is how they are meant to be written.

use std::collections::BTreeMap;

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::engine_config::EngineConfig;
use serde_json::{Value, json};

use crate::{error::FinkFatError, init_cli::ConfigCheckArgs, stream::load_configs};

/// Parameters left out of a file, by dotted key, with the value they take.
type Defaults = BTreeMap<String, Value>;

/// Outcome of the check of one file.
struct FileReport {
    /// The file checked.
    path: Utf8PathBuf,
    /// Its defaulted parameters (engine files only), or why it is invalid.
    outcome: Result<Defaults, String>,
}

impl FileReport {
    /// Report of `path`, with its error reduced to its message.
    fn new(path: &Utf8Path, outcome: Result<Defaults, Box<dyn std::error::Error>>) -> Self {
        Self {
            path: path.to_owned(),
            outcome: outcome.map_err(|error| error.to_string()),
        }
    }
}

/// Run `fink-fat config check` (see the [module doc](self)): check every
/// file given rather than stop at the first invalid one.
///
/// # Errors
/// At least one file is invalid.
pub fn config_check(args: &ConfigCheckArgs) -> Result<(), Box<dyn std::error::Error>> {
    let engine = args.engine.iter().map(|p| (p, check_engine(p)));
    let stream = args.stream.iter().map(|p| (p, check_stream(p)));
    let reports: Vec<FileReport> = engine
        .chain(stream)
        .map(|(path, outcome)| FileReport::new(path, outcome))
        .collect();

    if args.json {
        println!("{}", reports_json(&reports));
    } else {
        for report in &reports {
            match &report.outcome {
                Ok(_) => print!("{}", report_text(report)),
                Err(_) => eprint!("{}", report_text(report)),
            }
        }
    }

    let n_invalid = reports.iter().filter(|r| r.outcome.is_err()).count();
    if n_invalid > 0 {
        return Err(
            FinkFatError::Message(format!("{n_invalid} invalid configuration file(s)")).into(),
        );
    }
    Ok(())
}

/// Check an engine configuration file.
///
/// # Returns
/// Its defaulted parameters.
///
/// # Errors
/// The file cannot be read, parsed or validated.
fn check_engine(path: &Utf8Path) -> Result<Defaults, Box<dyn std::error::Error>> {
    let effective = EngineConfig::load_engine_config_validated(path)?;
    let file: Value = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
    Ok(defaulted(&serde_json::to_value(&effective)?, &file))
}

/// Check a stream configuration file and the engine configuration it names.
///
/// # Errors
/// See [`load_configs`].
fn check_stream(path: &Utf8Path) -> Result<Defaults, Box<dyn std::error::Error>> {
    load_configs(path)?;
    Ok(Defaults::new())
}

/// List the parameters of `effective` that `file` does not set (pure).
///
/// Only the presence of the keys is compared, never their values: the file
/// may write a duration as `"5 hours"` where the effective configuration
/// holds days. A key written in the file is set, even to `null` or to its
/// default. Lists are values, not looked into.
///
/// # Arguments
/// * `effective` – The configuration once loaded, defaults included.
/// * `file` – The content of the file.
fn defaulted(effective: &Value, file: &Value) -> Defaults {
    let mut defaults = Defaults::new();
    // An empty document parses as `null`: it sets nothing.
    collect_defaulted(
        effective,
        Some(file).filter(|f| !f.is_null()),
        "",
        &mut defaults,
    );
    defaults
}

/// Recursive part of [`defaulted`]: visit the value of `key`, which the file
/// sets to `file` (`None` when it does not).
fn collect_defaulted(effective: &Value, file: Option<&Value>, key: &str, out: &mut Defaults) {
    match (effective, file) {
        (Value::Object(fields), None | Some(Value::Object(_))) if !fields.is_empty() => {
            for (name, value) in fields {
                let child = if key.is_empty() {
                    name.clone()
                } else {
                    format!("{key}.{name}")
                };
                let set = file.and_then(|file| file.get(name));
                collect_defaulted(value, set, &child, out);
            }
        }
        (value, None) => {
            out.insert(key.to_owned(), value.clone());
        }
        (_, Some(_)) => {}
    }
}

/// Render one report for a terminal (pure).
fn report_text(report: &FileReport) -> String {
    match &report.outcome {
        Ok(defaults) => defaults
            .iter()
            .fold(format!("ok: {}\n", report.path), |text, (key, value)| {
                text + &format!("default: {key} = {value}\n")
            }),
        Err(error) => format!("invalid: {}: {error}\n", report.path),
    }
}

/// Render the reports for scripts (pure): one object whose `files` hold
/// `path`, `valid`, `error` (`null` when valid) and `defaults`.
fn reports_json(reports: &[FileReport]) -> Value {
    let files: Vec<Value> = reports
        .iter()
        .map(|report| {
            json!({
                "path": report.path.as_str(),
                "valid": report.outcome.is_ok(),
                "error": report.outcome.as_ref().err(),
                "defaults": report.outcome.as_ref().ok().cloned().unwrap_or_default(),
            })
        })
        .collect();
    json!({ "files": files })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(defaults: &Defaults) -> Vec<&str> {
        defaults.keys().map(String::as_str).collect()
    }

    #[test]
    fn only_the_absent_keys_are_defaulted() {
        let effective = json!({"a": 1, "s": {"x": 0.2, "y": null, "z": [1, 2]}});
        let file = json!({"s": {"x": "5 hours", "y": null}});
        let defaults = defaulted(&effective, &file);
        assert_eq!(keys(&defaults), ["a", "s.z"]);
        assert_eq!(defaults["s.z"], json!([1, 2]));
    }

    #[test]
    fn an_absent_section_lists_its_parameters() {
        let effective = json!({"s": {"t": {"x": 1, "y": 2}}, "empty": {}});
        assert_eq!(
            keys(&defaulted(&effective, &json!({}))),
            ["empty", "s.t.x", "s.t.y"]
        );
    }

    #[test]
    fn a_section_written_as_null_or_as_a_scalar_is_set() {
        let effective = json!({"s": {"x": 1}, "t": {"x": 1}});
        assert!(defaulted(&effective, &json!({"s": null, "t": "Auto"})).is_empty());
    }

    #[test]
    fn an_empty_file_takes_every_default() {
        // An empty YAML document is `null`, which sets nothing.
        let effective = json!({"a": 1});
        assert_eq!(keys(&defaulted(&effective, &Value::Null)), ["a"]);
    }

    #[test]
    fn reports_render_as_text_and_json() {
        let valid = FileReport {
            path: "e.yaml".into(),
            outcome: Ok(Defaults::from([("a.b".to_owned(), json!(3))])),
        };
        let invalid = FileReport {
            path: "s.yaml".into(),
            outcome: Err("boom".to_owned()),
        };
        assert_eq!(report_text(&valid), "ok: e.yaml\ndefault: a.b = 3\n");
        assert_eq!(report_text(&invalid), "invalid: s.yaml: boom\n");
        assert_eq!(
            reports_json(&[valid, invalid]),
            json!({"files": [
                {"path": "e.yaml", "valid": true, "error": null, "defaults": {"a.b": 3}},
                {"path": "s.yaml", "valid": false, "error": "boom", "defaults": {}},
            ]})
        );
    }
}
