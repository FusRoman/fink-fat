//! Tracking of known objects: one topocentric Kalman filter per lineage.
//!
//! - [`single_kalman`]: the filter itself, a [`single_kalman::KFState`] in
//!   attributable coordinates `(α, δ, α̇, δ̇, ρ, ρ̇)`, with its two-body
//!   propagation and its measurement update;
//! - [`lineage_filter`]: the filter of a lineage, with its association
//!   history and its absolute-magnitude estimate, started from a Gauss
//!   orbit of the seeding;
//! - [`search_region`]: the sky region where the next detection is looked
//!   for;
//! - [`branching`]: the multi-hypothesis tracking across visits and nights
//!   (branches, LLR scoring, pruning, snapshot);
//! - [`conversion`], [`observer_state`], [`constants`], [`ut1`]: the
//!   geometry and the time scales shared by the modules above.

pub mod branching;
pub mod constants;
pub mod conversion;
pub mod lineage_filter;
pub mod observer_state;
pub mod search_region;
pub mod single_kalman;
pub mod ut1;
