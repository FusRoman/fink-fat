//! # Fink-FAT
//!
//! Fink-FAT is the command-line entrypoint of the asteroid tracker. Its
//! subcommands are:
//!
//! - `track` — batch tracking of a Parquet alert file, night after night
//!   ([`crate::track`]);
//! - `stream` — real-time tracking of an alert stream (Fink's Kafka, or the
//!   replay of a Parquet dump), visit by visit ([`crate::stream`](mod@crate::stream));
//! - `config check` — validation of configuration files
//!   ([`crate::config_check`](mod@crate::config_check));
//! - `db` — status and migration of the Postgres schema
//!   ([`crate::db`](mod@crate::db));
//! - `convert` — export of the tracking state to Parquet or Postgres
//!   ([`crate::converter`]);
//! - `submit` — submission of eligible lineages to the Minor Planet Center
//!   ([`crate::submit`](mod@crate::submit)).
//!
//! The workspace crates it relies on:
//!
//! - `fink-fat-engine` — the tracking engine: seeding, Kalman filter banks,
//!   multi-hypothesis branching, snapshot and archive persistence,
//!   configuration;
//! - `fink-fat-stream` — the streaming driver behind `fink-fat stream`;
//! - `fink-fat-sql` — the Postgres schema, migrations and bulk loading;
//! - `fink-fat-ades` — ADES documents and MPC request/response handling.
//!
//! `fink-fat-eval` (evaluation tools) and `fink-fat-explorer` (web app) are
//! separate workspace members.
//!
//! ## Typical usage
//!
//! Track an alert file (one night, or several nights tagged with distinct
//! `night_id`s) with a validated configuration file:
//!
//! ```bash
//! fink-fat track --alerts /path/to/alerts.parquet --config config/engine_config.yaml
//! ```
//!
//! ## Runtime flow of `track`
//!
//! One invocation processes every night present in `--alerts`, in
//! chronological order:
//!
//! 1. Parse CLI arguments in [`crate::init_cli`].
//! 2. Load the alerts (Parquet) into an `ObsDataset`.
//! 3. Load the validated engine configuration and build the `KalmanContext`.
//! 4. Load the `BranchCollection` snapshot from `storage_path` if one exists,
//!    otherwise start from an empty collection.
//! 5. Split the dataset into per-night observation batches — a single batch
//!    (the whole dataset) if it carries no `night_id` index or only one
//!    night, otherwise one batch per `night_id`, sorted chronologically —
//!    and advance the collection through each batch in turn.
//! 6. Overwrite the on-disk snapshot with the result: always after the last
//!    night, and additionally every `--snapshot-every N` nights if that
//!    flag is set (useful to bound work lost to a crash mid-batch).
//!
//! For algorithmic details and configuration schemas, refer to
//! `fink-fat-engine`.
//!

pub mod config_check;
pub mod converter;
pub mod db;
pub mod error;
pub mod init_cli;
pub mod logging;
pub mod stream;
pub mod submit;
pub mod track;

use crate::{
    config_check::config_check,
    converter::convert,
    db::db,
    init_cli::{
        ConfigCommand,
        FinkFatCommands::{Config, Convert, Db, Stream, Submit, Track},
        cli_builder,
    },
    stream::stream,
    submit::{SubmitArgs, submit},
    track::tracking,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = cli_builder();

    match cli.command {
        Track(fink_fat_cli_args) => tracking(fink_fat_cli_args),
        Stream(stream_cli_args) => stream(stream_cli_args),
        Config(ConfigCommand::Check(args)) => config_check(&args),
        Db(command) => db(command),
        Convert {
            config,
            format,
            database_url,
            path_observation,
        } => convert(config, format, database_url, path_observation),
        Submit {
            lineages,
            csv,
            database_url,
            submitter_config,
            endpoint,
            dry_run,
            force,
            logs,
            log_file,
            log_level,
        } => submit(SubmitArgs {
            lineages,
            csv,
            database_url,
            submitter_config,
            endpoint: endpoint.into(),
            dry_run,
            force,
            logs,
            log_file,
            log_level,
        }),
    }
}

#[cfg(test)]
mod main_fink_fat_tests {
    use clap::Parser;
    use fink_fat_engine::engine_config::log_level::LogLevel;

    use crate::{
        init_cli::{FinkFatCli, FinkFatCliArgs},
        logging::parse_log_target_override,
    };

    #[test]
    fn config_check_needs_at_least_one_file() {
        let parse = |args: &[&str]| FinkFatCli::try_parse_from(args);
        assert!(parse(&["fink-fat", "config", "check"]).is_err());
        assert!(parse(&["fink-fat", "config", "check", "--json"]).is_err());
        assert!(
            parse(&[
                "fink-fat", "config", "check", "--engine", "e.yaml", "--stream", "s.yaml",
            ])
            .is_ok()
        );
    }

    #[test]
    fn parse_log_target_override_accepts_target_equals_level() {
        let (target, level) = parse_log_target_override("propagation=trace").unwrap();
        assert_eq!(target, "propagation");
        assert_eq!(level, LogLevel::Trace);
    }

    #[test]
    fn parse_log_target_override_rejects_missing_equals() {
        assert!(parse_log_target_override("propagation").is_err());
    }

    #[test]
    fn parse_log_target_override_rejects_unknown_level() {
        assert!(parse_log_target_override("propagation=verbose").is_err());
    }

    #[test]
    fn cli_accepts_repeated_log_target_flags() {
        let cli = FinkFatCliArgs::try_parse_from([
            "fink-fat",
            "--alerts",
            "alerts.parquet",
            "--config",
            "config.yml",
            "--log-target",
            "propagation=trace",
            "--log-target",
            "update=debug",
        ])
        .unwrap();

        assert_eq!(
            cli.log_targets,
            vec!["propagation=trace".to_string(), "update=debug".to_string()]
        );
    }

    #[test]
    fn cli_list_log_targets_does_not_require_alerts_or_config() {
        let cli = FinkFatCliArgs::try_parse_from(["fink-fat", "--list-log-targets"]).unwrap();
        assert!(cli.list_log_targets);
        assert!(cli.alerts.is_none());
        assert!(cli.config.is_none());
    }

    #[test]
    fn cli_requires_alerts_and_config_without_list_log_targets() {
        let err = FinkFatCliArgs::try_parse_from(["fink-fat"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn cli_snapshot_every_defaults_to_none() {
        let cli = FinkFatCliArgs::try_parse_from([
            "fink-fat",
            "--alerts",
            "alerts.parquet",
            "--config",
            "config.yml",
        ])
        .unwrap();
        assert_eq!(cli.snapshot_every, None);
    }

    #[test]
    fn cli_snapshot_every_parses_value() {
        let cli = FinkFatCliArgs::try_parse_from([
            "fink-fat",
            "--alerts",
            "alerts.parquet",
            "--config",
            "config.yml",
            "--snapshot-every",
            "10",
        ])
        .unwrap();
        assert_eq!(cli.snapshot_every, Some(10));
    }
}
