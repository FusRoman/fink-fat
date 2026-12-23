//! The seeding: new objects from the detections no lineage claimed.
//!
//! Each night, the seeding turns the night's leftover detections into the
//! orbits of new objects, in three stages:
//!
//! 1. [`intra_night`]: the detections of the night are linked into
//!    [`tracklet::Tracklet`]s (one object's detections within the night);
//! 2. [`inter_night`]: every tracklet of the window of recent nights (the
//!    seeds, kept in the [`store`]) is searched against the night's
//!    tracklets: a link is a pair that one two-body orbit explains;
//! 3. [`iod`]: three tracklets linked in a row over three nights (a
//!    [`store::Chain`]) get a Gauss orbit; the best orbits, one per
//!    tracklet, are the new objects.
//!
//! The caller sees two objects and one function:
//!
//! - [`SeedingContext`]: read-only, built once (configuration, link
//!   prior, error model);
//! - [`SeedingState`]: the window of recent tracklets, carried from night
//!   to night and into the engine snapshot;
//! - [`SeedingState::close_night`]: one night's leftovers in, the new
//!   objects' orbits out ([`NightSeeds`]); the tracklets of the chains
//!   returned are consumed.
//!
//! Each stage is also usable alone, as pure functions of documented types
//! (for tests and evaluation tools).

pub mod config;
pub mod context;
pub mod error;
pub mod inter_night;
pub mod intra_night;
pub mod iod;
pub mod sky;
pub mod state;
pub mod store;
pub mod tracklet;

pub use self::{
    config::SeedingConfig,
    context::SeedingContext,
    error::SeedingError,
    iod::SeedOrbit,
    state::{NightSeeds, SeedingReport, SeedingState, SeedingStateSnapshot},
};
