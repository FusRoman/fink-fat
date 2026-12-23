//! Multi-hypothesis tracking (MHT) of asteroids across nights.
//!
//! Each lineage (one tracked object) carries a topocentric Kalman filter
//! ([`LineageFilter`], a [`KalmanFilter`](crate::kalman::KalmanFilter) plus
//! its association history), started by the seeding from a Gauss orbit.
//! The filter says nothing about *which* observation of a visit it should
//! consume when several fall inside its search ellipse — an everyday
//! occurrence at LSST cadence. This module adds that layer: branching,
//! log-likelihood-ratio (LLR) scoring against a clutter background, and
//! per-lineage pruning (top-B, N-scan, stale purge).
//!
//! # The path of the data
//!
//! ```text
//! BranchCollection (night N−1)
//!   │  NightSession::begin                                  session/
//!   │  NightSession::apply_admin_commands                   lifecycle
//!   ▼
//! for each visit (one exposure epoch, see visit):
//!   observer state (VisitEphemeris)                         observer
//!   lineage index over the window → candidate lineages      prefilter/
//!   per candidate lineage, in parallel:
//!     pre-filter path test → associate                      association/
//!       predict_to → search region → candidates (χ² gate)
//!       → cascade → LLR → one branch per candidate + null
//!   per lineage: top-B cap                                  pruning
//!   ▼
//! NightSession::close                                       session/close
//!   per lineage: N-scan, stale purge (archive / trash)      pruning, archive
//!   discovery of new lineages from unclaimed observations   discovery, seed
//!   night report                                            night_report
//!   ▼
//! BranchCollection (night N) ── snapshot ──▶ disk           snapshot
//! ```
//!
//! [`BranchCollection::advance_one_night`] runs a whole night in batch; a
//! streaming consumer drives the [`NightSession`] visit by visit.
//!
//! # A branch is one association history
//!
//! A [`Branch`] is one [`LineageFilter`] plus the bookkeeping of the MHT
//! (cumulative LLR, ancestry for the N-scan, staleness counters). Every
//! candidate of a visit spawns its own branch, plus the null
//! (missed-detection) branch; the competing histories of a lineage are its
//! sibling branches, ranked by cumulative LLR.
//!
//! # Modules
//!
//! * the filter of a lineage: [`lineage_filter`], [`seed`] (starting it
//!   from an orbit or an arc), [`photometry`] (absolute magnitude, detection
//!   probability);
//! * one visit: [`visit`], [`observer`], [`prefilter`], [`association`];
//! * one night: [`session`], [`pruning`], [`discovery`], [`night_report`];
//! * across nights: [`collection`], [`snapshot`], [`lifecycle`] (classes,
//!   trash, admin commands), [`archive`], [`best_branch`];
//! * identifiers: [`branch_id`], [`run_id`].

pub mod archive;
pub mod association;
pub mod best_branch;
pub mod branch;
pub mod branch_id;
pub mod collection;
pub mod discovery;
pub mod lifecycle;
pub mod lineage_filter;
pub mod night_report;
pub mod observer;
pub mod photometry;
pub mod prefilter;
pub mod pruning;
pub mod run_id;
pub mod seed;
pub mod session;
pub mod snapshot;
#[cfg(test)]
pub(crate) mod test_support;
pub mod visit;

pub use archive::{ARCHIVE_LOG_FILENAME, ArchivedTrajectory};
pub use association::VisitSettings;
pub use branch::{Branch, BranchSnapshot};
pub use branch_id::BranchId;
pub use collection::BranchCollection;
pub use lifecycle::{
    AdminAction, AdminCommand, AppliedCommand, CommandOutcome, LifecycleMark, LineageClass,
    TrashedLineage,
};
pub use lineage_filter::{FilterModel, LineageFilter, PredictedFilter};
pub use night_report::{AlertCounts, LineageNightUpdate, NightReport};
pub use observer::{SiteEphemeris, VisitEphemeris};
pub use pruning::StaleReason;
pub use run_id::RunId;
pub use session::{GateRecord, IdCounters, NightRefused, NightSession, VisitOutcome};
pub use snapshot::{
    BranchCollectionSnapshot, SNAPSHOT_FILENAME, SNAPSHOT_HEADER_LEN, SNAPSHOT_MAGIC,
    SNAPSHOT_VERSION, decode_snapshot, encode_snapshot_into,
};
