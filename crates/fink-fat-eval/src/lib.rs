//! Ground-truth evaluation of the Fink-FAT tracking engine on simulated
//! data: the library shared by the binaries of `src/bin` (see the crate
//! README).

pub mod candidate_filters;
pub mod charts;
pub mod cli;
pub mod geometry_cache;
pub mod length_bin;
pub mod obs_truth;
pub mod population;
pub mod snapshot_report;
pub mod stats;
pub mod tracking_report;
