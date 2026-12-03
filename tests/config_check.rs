//! Black-box test of `fink-fat config check` (no database, no network).

use std::{fs, path::Path};

use assert_cmd::Command;
use tempfile::TempDir;

const ENGINE_CONFIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/config/engine_config.yaml");

/// `fink-fat config check <args…>`.
fn check(args: &[&str]) -> assert_cmd::assert::Assert {
    Command::cargo_bin("fink-fat")
        .unwrap()
        .args(["config", "check"])
        .args(args)
        .assert()
}

/// Write a stream configuration naming `engine_config`, with `source` fields.
fn stream_config(dir: &Path, engine_config: &str, extra: &str) -> String {
    let path = dir.join("stream.yaml");
    fs::write(
        &path,
        format!(
            "engine_config: {engine_config}\nsurvey: LSST\nsource:\n  kind: kafka\n  \
             bootstrap_servers: localhost:9092\n  topics: [t]\n  group_id: g\n{extra}"
        ),
    )
    .unwrap();
    path.to_str().unwrap().to_owned()
}

#[test]
fn valid_files_pass() {
    let dir = TempDir::new().unwrap();
    let stream = stream_config(dir.path(), ENGINE_CONFIG, "");
    check(&["--engine", ENGINE_CONFIG, "--stream", &stream]).success();
}

/// The parsed `--json` output of a check.
fn json(assert: assert_cmd::assert::Assert) -> serde_json::Value {
    serde_json::from_slice(&assert.get_output().stdout).unwrap()
}

#[test]
fn an_absent_engine_parameter_is_reported_with_its_default() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("engine.yaml");
    let text = fs::read_to_string(ENGINE_CONFIG).unwrap();
    let without: String = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("branch_cap:"))
        .map(|line| format!("{line}\n"))
        .collect();
    assert_ne!(text.lines().count(), without.lines().count());
    fs::write(&path, without).unwrap();

    let path = path.to_str().unwrap();
    let complete = json(check(&["--engine", ENGINE_CONFIG, "--json"]).success());
    assert!(
        complete["files"][0]["defaults"]
            .get("advance_params.branch_cap")
            .is_none()
    );

    let reduced = json(check(&["--engine", path, "--json"]).success());
    assert_eq!(reduced["files"][0]["valid"], true);
    assert!(reduced["files"][0]["defaults"]["advance_params.branch_cap"].is_number());
}

#[test]
fn json_reports_why_a_file_is_invalid() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("engine.yaml");
    let text = fs::read_to_string(ENGINE_CONFIG).unwrap();
    fs::write(&path, format!("{text}\ntypo: 1\n")).unwrap();
    let report = json(check(&["--engine", path.to_str().unwrap(), "--json"]).failure());
    let file = &report["files"][0];
    assert_eq!(file["valid"], false);
    assert!(file["error"].as_str().unwrap().contains("typo"), "{file}");
}

#[test]
fn one_invalid_file_fails_the_check_but_the_others_are_still_reported() {
    let dir = TempDir::new().unwrap();
    let stream = stream_config(dir.path(), ENGINE_CONFIG, "  typo: 1\n");
    let output = check(&["--engine", ENGINE_CONFIG, "--stream", &stream])
        .failure()
        .get_output()
        .clone();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stdout.contains(&format!("ok: {ENGINE_CONFIG}")), "{stdout}");
    assert!(stderr.contains(&format!("invalid: {stream}")), "{stderr}");
}

#[test]
fn a_stream_file_naming_a_missing_engine_file_fails() {
    let dir = TempDir::new().unwrap();
    let stream = stream_config(dir.path(), "/nonexistent/engine.yaml", "");
    check(&["--stream", &stream]).failure();
}
