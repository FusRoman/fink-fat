//! File I/O of the Fink-FAT engine.
//!
//! `fink-fat-engine` is a pure library: it encodes and decodes its state
//! (snapshot, framed logs) to and from bytes, but never opens a file. This
//! crate does the file side, for every binary that runs the engine
//! (`fink-fat track` / `convert`, `fink-fat-stream`, `fink-fat-eval`).
//!
//! | Module | Files | Engine encoding |
//! |--------|-------|-----------------|
//! | [`snapshot`] | `branch_collection.rkyv` | [`encode_snapshot_into`] / [`decode_snapshot`] |
//! | [`framed_file`] | any append-only `*.rkyvlog` | [`framed_log`] |
//! | [`archive`] | `archived_trajectories.rkyvlog` | [`framed_log`] of [`ArchivedTrajectory`] batches |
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

pub mod archive;
pub mod error;
pub mod framed_file;
pub mod snapshot;

pub use error::{IoError, Result};
