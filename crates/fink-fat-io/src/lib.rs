//! I/O of the Fink-FAT engine.
//!
//! `fink-fat-engine` is a pure library: it encodes and decodes its state
//! (snapshot, framed logs) to and from bytes, parses its configuration and
//! the UT1 data from text, and receives the ephemeris already loaded, but
//! never opens a file, reads the environment or the clock, or goes on the
//! network. This crate does that side, for every binary that runs the
//! engine (`fink-fat track` / `convert`, `fink-fat-stream`,
//! `fink-fat-eval`, `fink-fat-explorer`).
//!
//! | Module | Reads / writes | Engine side |
//! |--------|----------------|-------------|
//! | [`snapshot`] | `branch_collection.rkyv` | [`encode_snapshot_into`] / [`decode_snapshot`] |
//! | [`framed_file`] | any append-only `*.rkyvlog` | [`framed_log`] |
//! | [`archive`] | `archived_trajectories.rkyvlog` | [`framed_log`] of [`ArchivedTrajectory`] batches |
//! | [`config`] | the YAML configuration file, `FINK_FAT__*` variables | [`EngineConfig::from_yaml_and_env`] |
//! | [`ephem`] | JPL ephemeris kernels (network, `outfit`'s cache) | [`EphemState`], [`KalmanContextConfig::build`] |
//! | [`ut1`] | JPL EOP2 file (network, user cache), clock | [`ut1::parse`], [`Freshness`] |
//! | [`logging`] | daily-rotated log files, terminal | [`filter_directive`] |
//! | [`link_prior`] | the intra-night link-prior file | [`LinkPriorFile`] |
//! | [`seeding`] | the link prior named by the configuration | [`SeedingContext::new`] |
//!
//! Every function takes the path explicitly; the standard locations under
//! the engine's `storage_path` come from
//! [`EngineConfig::snapshot_path`](fink_fat_engine::engine_config::EngineConfig::snapshot_path)
//! and
//! [`EngineConfig::archive_log_path`](fink_fat_engine::engine_config::EngineConfig::archive_log_path).
//!
//! [`encode_snapshot_into`]: fink_fat_engine::topocentric_kf::branching::encode_snapshot_into
//! [`decode_snapshot`]: fink_fat_engine::topocentric_kf::branching::decode_snapshot
//! [`framed_log`]: fink_fat_engine::framed_log
//! [`ArchivedTrajectory`]: fink_fat_engine::topocentric_kf::branching::ArchivedTrajectory
//! [`EngineConfig::from_yaml_and_env`]: fink_fat_engine::engine_config::EngineConfig::from_yaml_and_env
//! [`EphemState`]: fink_fat_engine::topocentric_kf::observer_state::EphemState
//! [`KalmanContextConfig::build`]: fink_fat_engine::engine_config::kalman_context::KalmanContextConfig::build
//! [`ut1::parse`]: fink_fat_engine::topocentric_kf::ut1::parse
//! [`Freshness`]: fink_fat_engine::topocentric_kf::ut1::Freshness
//! [`filter_directive`]: fink_fat_engine::logging::filter::filter_directive
//! [`LinkPriorFile`]: fink_fat_engine::seeding::intra_night::LinkPriorFile
//! [`SeedingContext::new`]: fink_fat_engine::seeding::SeedingContext::new

pub mod archive;
pub mod config;
pub mod ephem;
pub mod error;
pub mod framed_file;
pub mod link_prior;
pub mod logging;
pub mod seeding;
pub mod snapshot;
pub mod ut1;

pub use error::{IoError, Result};
