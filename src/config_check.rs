//! `fink-fat config check`: validate configuration files without running
//! anything.
//!
//! Each file goes through the loader its subcommand uses in production
//! ([`load_configs`] for `stream`, the engine's own for `track` and the
//! explorer), so a file that passes is one the pipeline accepts. Nothing is
//! contacted: no Kafka broker, no database, no ephemeris download.

use camino::Utf8Path;
use fink_fat_engine::engine_config::EngineConfig;

use crate::{error::FinkFatError, init_cli::ConfigCheckArgs, stream::load_configs};

/// Run `fink-fat config check` (see the [module doc](self)): check every
/// file given, one line per file, rather than stop at the first invalid one.
///
/// # Errors
/// At least one file is invalid.
pub fn config_check(args: &ConfigCheckArgs) -> Result<(), Box<dyn std::error::Error>> {
    let engine = args.engine.iter().map(|path| (path, check_engine(path)));
    let stream = args.stream.iter().map(|path| (path, check_stream(path)));

    let mut n_invalid = 0;
    for (path, outcome) in engine.chain(stream) {
        match outcome {
            Ok(()) => println!("ok: {path}"),
            Err(error) => {
                n_invalid += 1;
                eprintln!("invalid: {path}: {error}");
            }
        }
    }
    if n_invalid > 0 {
        return Err(
            FinkFatError::Message(format!("{n_invalid} invalid configuration file(s)")).into(),
        );
    }
    Ok(())
}

/// Check an engine configuration file.
///
/// # Errors
/// The file cannot be read, parsed or validated.
fn check_engine(path: &Utf8Path) -> Result<(), Box<dyn std::error::Error>> {
    EngineConfig::load_engine_config_validated(path)?;
    Ok(())
}

/// Check a stream configuration file and the engine configuration it names.
///
/// # Errors
/// See [`load_configs`].
fn check_stream(path: &Utf8Path) -> Result<(), Box<dyn std::error::Error>> {
    load_configs(path)?;
    Ok(())
}
