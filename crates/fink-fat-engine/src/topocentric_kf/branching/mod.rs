//! Track-oriented multi-hypothesis-tracking (MHT) across nights.
//!
//! Each lineage carries a single topocentric Kalman filter
//! ([`LineageFilter`](crate::topocentric_kf::lineage_filter::LineageFilter)),
//! started by the seeding from a Gauss orbit. The filter says nothing about
//! *which* observation of a visit it should consume when several fall
//! inside its predicted search ellipse — an everyday occurrence at LSST
//! cadence. This module adds that layer: branching, log-likelihood-ratio
//! (LLR) scoring against a clutter background, and cross-branch pruning
//! (top-B + N-scan).
//!
//! # A branch is one association history
//!
//! A [`Branch`] is one filter plus the association history it has consumed
//! (`track_ids`). Every candidate of a visit spawns its own branch, plus
//! the null (missed-detection) branch; the competing histories of a
//! lineage are its sibling branches, ranked by cumulative LLR.
//!
//! # Scope of this module
//!
//! Implemented here: candidate search (§ [`candidate_search`]), detection
//! probability from a running absolute-magnitude estimate (§
//! [`detection_probability`]), LLR scoring (§ [`llr_score`]), the [`Branch`]
//! bookkeeping type, cross-branch pruning (§ [`pruning`]), grouping a night's
//! observations into distinct exposure epochs (§ [`visit`] — LSST cadence
//! means a night is hundreds of epochs, not one), the per-visit branch/
//! score/prune step for *existing* lineages (§ [`orchestrate`]), the coarse
//! pre-filter that spares a visit the lineages nowhere near it (§
//! [`prefilter`]), seeding
//! *brand-new* lineages from unclaimed observations (§ [`discovery`]), the
//! lineage classes and the trash of stale protected lineages (§
//! [`lifecycle`]), the per-lineage storage of a night's live branches (§
//! [`lineage_slots`]), the best branch of a lineage (§ [`best_branch`]), the
//! report of each night (§ [`night_report`]), and
//! [`BranchCollection`] (§ [`collection`]), the single entry point that ties
//! both into fink-fat's night-after-night loop.
//!
//! Persistence across process runs goes through
//! [`BranchCollection`]'s snapshot (see [`collection`]).
//!
//! # Test coverage note
//!
//! Every [`LineageFilter`](crate::topocentric_kf::lineage_filter::LineageFilter)
//! borrows a live `KalmanContext` (network-loaded JPL ephemeris + UT1 data), so
//! nothing that holds one — including [`Branch`] — can be built in a fast,
//! offline unit test (a pre-existing limitation of the crate, not introduced
//! here). Unit tests in this module are therefore concentrated on the pure,
//! `KFState`-free functions: LLR scoring, clutter density, detection
//! probability, and candidate search over hand-built `SearchRegion` values.

pub mod archive;
pub mod best_branch;
pub mod branch;
pub mod branch_id;
pub mod candidate_filters;
pub mod candidate_search;
pub mod collection;
pub mod detection_probability;
pub mod discovery;
pub mod lifecycle;
pub mod lineage_slots;
pub mod llr_score;
pub mod night_report;
pub mod night_session;
pub mod orchestrate;
pub mod prefilter;
pub mod pruning;
pub mod run_id;
pub mod visit;

pub use archive::{ARCHIVE_LOG_FILENAME, ArchivedTrajectory};
pub use branch::{Branch, BranchSnapshot};
pub use branch_id::BranchId;
pub use collection::{
    BranchCollection, BranchCollectionSnapshot, SNAPSHOT_FILENAME, SNAPSHOT_HEADER_LEN,
    SNAPSHOT_MAGIC, SNAPSHOT_VERSION, decode_snapshot, encode_snapshot_into,
};
pub use lifecycle::{
    AdminAction, AdminCommand, AppliedCommand, CommandOutcome, LifecycleMark, LineageClass,
    TrashedLineage,
};
pub use night_report::{AlertCounts, LineageNightUpdate, NightReport};
pub use night_session::{IdCounters, NightRefused, NightSession, VisitOutcome};
pub use pruning::StaleReason;
pub use run_id::RunId;
