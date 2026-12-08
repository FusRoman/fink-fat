//! Domain types shared across fink-fat crates.
//!
//! Every item here is a plain data type or a pure function, and every
//! dependency compiles for `wasm32-unknown-unknown`: the web client of
//! `fink-fat-explorer` uses this crate, alongside the engine, the SQL
//! writers and the `fink-fat submit` CLI. A type lives here when more than
//! one of them needs it, so that it has a single definition.
//!
//! # Module layout
//!
//! - [`lineage_class`] — [`LineageClass`], how much evidence a lineage holds.
//! - [`lineage_lifecycle`] — [`StaleReason`], [`AdminAction`] and
//!   [`CommandOutcome`], the vocabulary of the lineage trash.
//! - [`quality_tier`] — [`QualityTier`], the orbit-fit quality cascade
//!   deciding whether a lineage is worth submitting to the MPC.

pub mod lineage_class;
pub mod lineage_lifecycle;
pub mod quality_tier;

pub use lineage_class::LineageClass;
pub use lineage_lifecycle::{AdminAction, CommandOutcome, StaleReason};
pub use quality_tier::QualityTier;
