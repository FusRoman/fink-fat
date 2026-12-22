//! Crate-level error types of `fink-fat-engine`.
//!
//! [`EngineError`] aggregates the errors of every subsystem (configuration,
//! seeding, snapshot, `outfit`, `photom`, `hifitime`) through `#[from]`
//! conversions, so that engine entry points can propagate them with `?`.

use std::io;

use hifitime::HifitimeError;
use outfit::OutfitError;
use photom::{NightId, observation_dataset::ObsDatasetError};
use thiserror::Error;

use crate::{engine_config::error::ConfigError, seeding::error::SeedingError};

/// Unified error type of the engine's entry points.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Error from the `outfit` crate (ephemeris, observer cache, Kepler solver).
    #[error(transparent)]
    Outfit(#[from] OutfitError),

    /// Config validation error
    #[error(transparent)]
    Config(#[from] ConfigError),

    /// ObsDataset error coming from the `photom` crate.
    #[error(transparent)]
    ObsDataset(#[from] ObsDatasetError),

    /// Time scale error from the `hifitime` crate (e.g. UT1 provider issues).
    #[error(transparent)]
    Ut1(#[from] HifitimeError),

    /// Seeding error.
    #[error(transparent)]
    Seeding(#[from] SeedingError),

    /// A night was opened on a collection that already closed it, or a later
    /// night (see
    /// [`BranchCollection::last_closed_night_id`](crate::topocentric_kf::branching::BranchCollection::last_closed_night_id)).
    /// Advancing it again would re-seed its observations and double-count
    /// the night.
    #[error("night {night_id} is not after the last closed night {last_closed}")]
    NightAlreadyClosed {
        /// Night the caller tried to open.
        night_id: NightId,
        /// Last night the collection closed.
        last_closed: NightId,
    },

    /// A branch-collection snapshot failed to encode or decode.
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),

    /// A frame of an append-only log failed to encode or decode.
    #[error(transparent)]
    Frame(#[from] FrameError),
}

/// Failure to encode or decode a branch-collection snapshot (see
/// [`encode_snapshot_into`](crate::topocentric_kf::branching::encode_snapshot_into)
/// and [`decode_snapshot`](crate::topocentric_kf::branching::decode_snapshot)).
#[derive(Debug, Error)]
pub enum SnapshotError {
    /// The file does not start with the snapshot magic.
    #[error("not a fink-fat snapshot (no FFATSNAP header)")]
    NotASnapshot,

    /// The file starts with the snapshot magic but is shorter than the header.
    #[error("snapshot header is truncated")]
    TruncatedHeader,

    /// The header carries another format version than this build's: the
    /// snapshot was written by another fink-fat version (no upgrade exists).
    #[error(
        "unsupported snapshot format version {0} (this build reads version {current}): it was written \
         by another fink-fat version; start the run again from an empty storage",
        current = crate::topocentric_kf::branching::SNAPSHOT_VERSION
    )]
    UnsupportedVersion(u32),

    /// The rkyv payload failed to serialize.
    #[error("snapshot encoding failed: {0}")]
    Encode(String),

    /// The rkyv payload failed validation or deserialization.
    #[error("snapshot decoding failed: {0}")]
    Decode(String),

    /// The payload decoded, but its seeding state is inconsistent.
    #[error("snapshot seeding state is inconsistent: {0}")]
    Seeding(String),

    /// The writer the snapshot is encoded into failed.
    #[error("snapshot write failed: {0}")]
    Write(#[source] io::Error),
}

/// Failure to encode or decode one frame of an append-only log (see
/// [`framed_log`](crate::framed_log)).
#[derive(Debug, Error)]
pub enum FrameError {
    /// The value failed to serialize.
    #[error("frame encoding failed: {0}")]
    Encode(String),

    /// A complete frame failed rkyv validation: the log is corrupt (a torn
    /// tail is not an error).
    #[error("corrupt frame at byte {offset}: {message}")]
    Decode {
        /// Byte offset of the frame's length prefix in its log.
        offset: u64,
        /// rkyv's description of the failure.
        message: String,
    },
}

/// Errors that can occur during a [`crate::topocentric_kf::single_kalman::KFState::update`] step.
#[derive(Debug, thiserror::Error)]
pub enum KFUpdateError {
    /// The innovation covariance matrix $S$ is singular and cannot be inverted.
    #[error("innovation covariance matrix S is singular")]
    SingularInnovationCovariance,
}
