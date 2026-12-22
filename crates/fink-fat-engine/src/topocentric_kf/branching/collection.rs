//! Night-to-night container for the whole set of live branches — the single
//! entry point for running fink-fat's per-night loop.
//!
//! # Integration point
//!
//! Night 0 and every subsequent night are the **same call**:
//! [`BranchCollection::advance_one_night`] skips the update phase when
//! `self` is empty (nothing to propagate yet) and runs it otherwise. A
//! caller never special-cases "first night" vs. "later night":
//!
//! ```ignore
//! let seeding_context = fink_fat_io::seeding::context(&engine_config.seeding)?;
//! let mut collection = BranchCollection::empty();
//! for (night_id, night_obs) in &nights_in_order {
//!     if collection.is_night_closed(*night_id) {
//!         continue; // already advanced by a previous run
//!     }
//!     let step = collection.current_step;
//!     collection = collection.advance_one_night(
//!         night_obs,
//!         &obs_dataset,
//!         &engine_config,
//!         &kalman_context,
//!         &seeding_context,
//!         step,
//!         Some(*night_id),
//!     )?;
//! }
//! fink_fat_io::snapshot::save(&snapshot_path, &collection)?;
//! ```
//!
//! A streaming caller that receives a night visit by visit drives the same
//! pipeline through a [`NightSession`] instead.
//!
//! # Snapshot file format
//!
//! [`encode_snapshot_into`] writes a
//! [`SNAPSHOT_HEADER_LEN`]-byte header — the [`SNAPSHOT_MAGIC`], the format
//! version ([`SNAPSHOT_VERSION`], little-endian `u32`) and zero padding —
//! followed by the rkyv-encoded [`BranchCollectionSnapshot`]. The header
//! length is a multiple of 16 so the payload keeps rkyv's alignment inside
//! the memory-mapped file.
//!
//! There is no upgrade path: a file of another version, or without the
//! magic, is refused with a clear error. Bump [`SNAPSHOT_VERSION`] at every
//! change of the snapshot's layout; the run then starts again from scratch.
//!
//! Only the encoding lives here: reading the file (memory map) and writing it
//! durably (temporary file, fsync, atomic rename) is `fink_fat_io::snapshot`.

use std::collections::HashSet;
use std::io::Write;

use photom::{
    NightId,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};

use crate::{
    engine_config::{kalman_context::KalmanContext, main_config::EngineConfig},
    error::{EngineError, SnapshotError},
    seeding::{SeedingContext, SeedingState, SeedingStateSnapshot},
    sky_index::healpix_binner::HealpixBinner,
    topocentric_kf::branching::{
        ArchivedTrajectory, Branch, BranchSnapshot,
        lifecycle::{AppliedCommand, TrashedLineage, TrashedLineageSnapshot},
        night_report::NightReport,
        night_session::{IdCounters, NightSession},
        orchestrate::{GateRecord, OrchestrateEvent},
        run_id::RunId,
        visit::group_observations_into_visits,
    },
};

/// Filename the [`BranchCollectionSnapshot`] is written to under
/// [`EngineConfig::storage_path_buf`] — shared by `fink-fat` (the real
/// engine binary, which writes it after the last night of a run, and every
/// `--snapshot-every N` nights when that flag is set) and `fink-fat-eval`
/// (which only reads it, for `tracking_analysis --from-snapshot`).
pub const SNAPSHOT_FILENAME: &str = "branch_collection.rkyv";

/// First bytes of every snapshot file (see the
/// [module doc](self#snapshot-file-format)).
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"FFATSNAP";

/// Snapshot format version written and read by this build — the only one it
/// reads (see the [module doc](self#snapshot-file-format)).
pub const SNAPSHOT_VERSION: u32 = 7;

/// Byte length of the snapshot header: magic, version, padding.
pub const SNAPSHOT_HEADER_LEN: usize = 16;

/// Header written in front of a snapshot payload: the magic, the version
/// and zero padding.
fn snapshot_header() -> [u8; SNAPSHOT_HEADER_LEN] {
    let mut header = [0; SNAPSHOT_HEADER_LEN];
    header[..SNAPSHOT_MAGIC.len()].copy_from_slice(&SNAPSHOT_MAGIC);
    header[SNAPSHOT_MAGIC.len()..SNAPSHOT_MAGIC.len() + 4]
        .copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    header
}

/// Check the header at the start of `bytes` (the whole file is fine). Pure:
/// the payload itself is not validated.
///
/// # Errors
/// [`SnapshotError::NotASnapshot`] without the magic,
/// [`SnapshotError::TruncatedHeader`] when the file stops inside the header,
/// [`SnapshotError::UnsupportedVersion`] for another version than
/// [`SNAPSHOT_VERSION`].
fn check_snapshot_header(bytes: &[u8]) -> Result<(), SnapshotError> {
    if !bytes.starts_with(&SNAPSHOT_MAGIC) {
        return Err(SnapshotError::NotASnapshot);
    }
    let version = bytes
        .get(SNAPSHOT_MAGIC.len()..SNAPSHOT_MAGIC.len() + 4)
        .filter(|_| bytes.len() >= SNAPSHOT_HEADER_LEN)
        .ok_or(SnapshotError::TruncatedHeader)?;
    match u32::from_le_bytes(version.try_into().expect("4-byte slice")) {
        SNAPSHOT_VERSION => Ok(()),
        other => Err(SnapshotError::UnsupportedVersion(other)),
    }
}

/// The full set of live branches tracked across nights — one entry per
/// surviving candidate association history, possibly several per original
/// lineage once ambiguity has forced branching.
///
/// `Clone` is a full deep copy of every branch — fine for evaluation tools
/// comparing two consecutive nights, never on the tracking path (see
/// [`Self::advance_one_night`]).
#[derive(Clone, Default)]
pub struct BranchCollection<'state_lf, 'filter_config> {
    pub branches: Vec<Branch<'state_lf, 'filter_config>>,
    /// Exposed for observability, not just diagnostics: observations
    /// consumed by a candidate extension of an existing lineage during the
    /// night just advanced, where that candidate branch was itself pruned
    /// before surviving to `branches` — see
    /// [`NightSession::close`]. These were already given back to that same
    /// night's discovery
    /// step this same night (see that method's doc), so a caller does not
    /// need to do anything with this field to benefit from that — it's
    /// informational only at this point (e.g. for reporting/telemetry).
    /// Empty before the first `advance_one_night` call and on nights where
    /// `self` started empty (nothing to advance/prune).
    pub last_night_consumed_then_pruned_ids: HashSet<ObsId>,
    /// Per-lineage gate records from the night just advanced — passive
    /// diagnostics for gate-selectivity analysis (see
    /// [`GateRecord`]). Not persisted in the
    /// snapshot (ephemeral, one night's worth); empty before the first
    /// `advance_one_night` and on nights that started empty.
    pub last_night_gate_records: Vec<GateRecord>,
    /// Night index this collection was last advanced to — the `current_step`
    /// a caller should pass into the next [`Self::advance_one_night`] call.
    /// `0` for a fresh/empty collection.
    pub current_step: usize,
    /// Next free branch / lineage ids, persisted so that no id is ever
    /// handed out twice across nights or process restarts (see
    /// [`IdCounters`]).
    pub ids: IdCounters,
    /// The run these ids belong to (see [`RunId`]); `None` for a
    /// collection built by hand or read from a snapshot older than format
    /// `2`. Carried unchanged through every night.
    pub run_id: Option<RunId>,
    /// Last night advanced with a known [`NightId`]; `None` for a fresh
    /// collection, or when no night was ever named. A
    /// night at or before it is refused by [`NightSession::begin`] (see
    /// [`Self::is_night_closed`]).
    pub last_closed_night_id: Option<NightId>,
    /// Reconstructions of the lineages that stopped being propagated
    /// **during the night just advanced** — see [`ArchivedTrajectory`] and
    /// [`purge_stale_lineages`](super::pruning::purge_stale_lineages).
    ///
    /// **Not cumulative** during live tracking: [`Self::advance_one_night`]
    /// returns only this night's fresh batch here (like `last_night_*`), not
    /// the run's full archive — the caller (`fink-fat track`'s loop) is
    /// expected to append it to the on-disk log
    /// (`fink_fat_io::archive::Appender`) and drop it before the next call,
    /// rather than let it accumulate in RAM for the whole run (that
    /// accumulation, plus a full clone of it every night, is exactly what
    /// this field's contract used to cost before archived trajectories
    /// moved to a dedicated append-only log — see
    /// [`super::ARCHIVE_LOG_FILENAME`]).
    ///
    /// Offline consumers (`fink-fat convert`, `tracking_analysis`) that need
    /// the *full* run's archive should instead load it explicitly with
    /// `fink_fat_io::archive::read_log` and assign it to this field themselves
    /// after loading a snapshot — at that point it *is* the cumulative
    /// history, since nothing else populates it. This dual meaning
    /// (per-night delta during tracking vs. explicit cumulative load
    /// offline) is a deliberate trade-off to avoid a signature change
    /// rippling through every offline consumer of `.archived`.
    pub archived: Vec<ArchivedTrajectory>,
    /// Protected lineages out of the live set, waiting for an admin to
    /// delete or reactivate them (see [`lifecycle`](super::lifecycle)).
    /// Persisted, never propagated; their branches stay in the database's
    /// trajectory tables ([`Self::published_branches`]).
    pub trashed: Vec<TrashedLineage<'state_lf, 'filter_config>>,
    /// Admin commands applied by the engine whose outcome the database may
    /// not have recorded yet (see
    /// [`lifecycle`](super::lifecycle#exactly-once)). Persisted; a caller
    /// clears it once a sync recorded them. Recording them again is
    /// harmless.
    pub pending_command_outcomes: Vec<AppliedCommand>,
    /// What happened during the night just advanced (see
    /// [`night_report`](super::night_report)), its alert counts at zero;
    /// `None` before the first night and after a snapshot load. Not
    /// persisted: a caller that publishes it moves it to
    /// [`Self::pending_night_reports`] before saving the snapshot.
    pub last_night_report: Option<NightReport>,
    /// Night reports the database may not have written yet (see
    /// [`night_report`](super::night_report#exactly-once)). Persisted; a
    /// caller clears it once a sync wrote them. Writing them again is
    /// harmless.
    pub pending_night_reports: Vec<NightReport>,
    /// The seeding's window of recent tracklets and their links (see
    /// [`SeedingState`]). Persisted.
    pub seeding: SeedingState,
}

/// Owned, borrow-free snapshot of a [`BranchCollection`], for persisting the
/// pipeline's state to disk at the end of a night and reloading it at the
/// start of the next one (see [`BranchCollection::to_snapshot`]).
///
/// Neither the live [`KalmanContext`]
/// nor the [`EngineConfig`] are part of the snapshot: both are cheap for the
/// caller to hold onto (or rebuild) across a process restart, and are
/// re-supplied to [`BranchCollection::from_snapshot`].
///
/// On disk it is framed by a versioned header (see the
/// [module doc](self#snapshot-file-format)); this struct is the payload of
/// format [`SNAPSHOT_VERSION`].
#[derive(Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BranchCollectionSnapshot {
    pub branches: Vec<BranchSnapshot>,
    pub last_night_consumed_then_pruned_ids: HashSet<ObsId>,
    pub current_step: usize,
    /// See [`BranchCollection::ids`].
    pub ids: IdCounters,
    /// See [`BranchCollection::last_closed_night_id`], as its raw `u32`.
    pub last_closed_night_id: Option<u32>,
    /// See [`BranchCollection::run_id`].
    pub run_id: Option<RunId>,
    /// See [`BranchCollection::trashed`].
    pub trashed: Vec<TrashedLineageSnapshot>,
    /// See [`BranchCollection::pending_command_outcomes`].
    pub pending_command_outcomes: Vec<AppliedCommand>,
    /// See [`BranchCollection::pending_night_reports`].
    pub pending_night_reports: Vec<NightReport>,
    /// See [`BranchCollection::seeding`].
    pub seeding: SeedingStateSnapshot,
}

/// Decode a whole snapshot file's `bytes`.
///
/// `bytes` must start on a 16-byte boundary (true of a memory map) so the
/// payload keeps rkyv's alignment.
///
/// # Errors
/// [`SnapshotError::NotASnapshot`] without the magic,
/// [`SnapshotError::TruncatedHeader`] when the file stops inside the header,
/// [`SnapshotError::UnsupportedVersion`] for another version than
/// [`SNAPSHOT_VERSION`], [`SnapshotError::Decode`] when the payload fails
/// rkyv validation.
pub fn decode_snapshot(bytes: &[u8]) -> Result<BranchCollectionSnapshot, SnapshotError> {
    check_snapshot_header(bytes)?;
    rkyv::from_bytes::<BranchCollectionSnapshot, rkyv::rancor::Error>(&bytes[SNAPSHOT_HEADER_LEN..])
        .map_err(|e| SnapshotError::Decode(e.to_string()))
}

/// Encode `snapshot` into `writer` in the current format
/// ([`SNAPSHOT_VERSION`]): the header, then the rkyv payload (see the
/// [module doc](self#snapshot-file-format)).
///
/// The payload is streamed into `writer` instead of first materializing the
/// whole serialized buffer on the heap (a multi-GB allocation at scale).
/// The caller owns buffering and durability: wrap a file in a `BufWriter`,
/// and fsync it once this returns.
///
/// # Arguments
/// * `snapshot` – The collection state to encode.
/// * `writer` – Destination, positioned where the snapshot starts.
///
/// # Returns
/// `writer`, handed back so the caller can flush and sync it.
///
/// # Errors
/// [`SnapshotError::Write`] when writing the header fails,
/// [`SnapshotError::Encode`] when serializing (or writing) the payload fails.
pub fn encode_snapshot_into<W: Write>(
    snapshot: &BranchCollectionSnapshot,
    mut writer: W,
) -> Result<W, SnapshotError> {
    writer
        .write_all(&snapshot_header())
        .map_err(SnapshotError::Write)?;
    Ok(rkyv::api::high::to_bytes_in::<_, rkyv::rancor::Error>(
        snapshot,
        rkyv::ser::writer::IoWriter::new(writer),
    )
    .map_err(|e| SnapshotError::Encode(e.to_string()))?
    .into_inner())
}

use crate::logging::LogTarget;

/// Structured log events for the per-night `BranchCollection` pipeline
/// entry point. See [`crate::logging`] for the `.emit()` pattern.
pub enum CollectionEvent {
    Start,
    InputSummary {
        n_observations: usize,
        current_step: usize,
    },
    SkipPropagation,
    Advancing,
    SeedingNewLineages,
    End {
        n_branches: usize,
    },
}

crate::impl_log_target!(
    CollectionEvent,
    "collection",
    "Per-night BranchCollection pipeline entry point (advance_one_night)",
    [tracing::Level::INFO, tracing::Level::DEBUG]
);

impl CollectionEvent {
    pub fn emit(&self) {
        use CollectionEvent::*;
        match self {
            Start => {
                tracing::info!(target: CollectionEvent::TARGET, "Start of the advance one night pipeline")
            }
            InputSummary {
                n_observations,
                current_step,
            } => tracing::debug!(
                target: CollectionEvent::TARGET, n_observations, current_step, "Advance one night: input summary"
            ),
            SkipPropagation => tracing::info!(
                target: CollectionEvent::TARGET, "Branches is empty, skip the kalman propagation"
            ),
            Advancing => tracing::info!(
                target: CollectionEvent::TARGET, "Find previous branches, perform kalman one night advance"
            ),
            SeedingNewLineages => {
                tracing::info!(target: CollectionEvent::TARGET, "Start new seeds generation")
            }
            End { n_branches } => tracing::info!(
                target: CollectionEvent::TARGET, n_branches, "End of the advance one night pipeline"
            ),
        }
    }

    pub fn span() -> tracing::Span {
        tracing::info_span!(target: CollectionEvent::TARGET, "Advance one night")
    }
}

impl<'state_lf, 'filter_config> BranchCollection<'state_lf, 'filter_config> {
    /// Convert to an owned, borrow-free snapshot suitable for on-disk
    /// persistence (see [`BranchCollectionSnapshot`] and
    /// [`encode_snapshot_into`]).
    pub fn to_snapshot(&self) -> BranchCollectionSnapshot {
        BranchCollectionSnapshot {
            branches: self.branches.iter().map(Branch::to_snapshot).collect(),
            last_night_consumed_then_pruned_ids: self.last_night_consumed_then_pruned_ids.clone(),
            current_step: self.current_step,
            ids: self.ids,
            last_closed_night_id: self.last_closed_night_id.map(u32::from),
            run_id: self.run_id,
            trashed: self
                .trashed
                .iter()
                .map(TrashedLineage::to_snapshot)
                .collect(),
            pending_command_outcomes: self.pending_command_outcomes.clone(),
            pending_night_reports: self.pending_night_reports.clone(),
            seeding: self.seeding.to_snapshot(),
        }
    }

    /// Rebuild a full [`BranchCollection`] from a snapshot previously
    /// produced by [`Self::to_snapshot`], reattaching the live
    /// `kalman_context`/`engine_config` the caller already holds (the same
    /// arguments it would pass to [`Self::advance_one_night`]).
    ///
    /// # Errors
    /// [`SnapshotError::Seeding`] when the seeding state of the snapshot is
    /// inconsistent.
    pub fn from_snapshot(
        snapshot: BranchCollectionSnapshot,
        kalman_context: &'state_lf KalmanContext,
        engine_config: &'filter_config EngineConfig,
    ) -> Result<Self, SnapshotError> {
        let seeding =
            SeedingState::from_snapshot(snapshot.seeding).map_err(SnapshotError::Seeding)?;
        Ok(Self {
            branches: snapshot
                .branches
                .into_iter()
                .map(|b| Branch::from_snapshot(b, kalman_context, &engine_config.lineage_filter))
                .collect(),
            last_night_consumed_then_pruned_ids: snapshot.last_night_consumed_then_pruned_ids,
            last_night_gate_records: Vec::new(),
            current_step: snapshot.current_step,
            ids: snapshot.ids,
            run_id: snapshot.run_id,
            last_closed_night_id: snapshot.last_closed_night_id.map(NightId),
            // Archived trajectories no longer round-trip through the
            // snapshot (see `BranchCollection::archived`'s doc) — a run
            // resuming from this snapshot has no need for its prior
            // archive, which lives entirely in the separate append-only log
            // instead.
            archived: Vec::new(),
            trashed: snapshot
                .trashed
                .into_iter()
                .map(|t| {
                    TrashedLineage::from_snapshot(t, kalman_context, &engine_config.lineage_filter)
                })
                .collect(),
            pending_command_outcomes: snapshot.pending_command_outcomes,
            last_night_report: None,
            pending_night_reports: snapshot.pending_night_reports,
            seeding,
        })
    }

    /// Whether `night_id` was already advanced into this collection — it is
    /// at or before [`Self::last_closed_night_id`]. A resumed run skips such
    /// nights; [`NightSession::begin`] refuses them.
    pub fn is_night_closed(&self, night_id: NightId) -> bool {
        self.last_closed_night_id
            .is_some_and(|last_closed| night_id <= last_closed)
    }

    pub fn empty() -> Self {
        BranchCollection {
            branches: Vec::new(),
            last_night_consumed_then_pruned_ids: HashSet::new(),
            last_night_gate_records: Vec::new(),
            current_step: 0,
            ids: IdCounters::default(),
            run_id: None,
            last_closed_night_id: None,
            archived: Vec::new(),
            trashed: Vec::new(),
            pending_command_outcomes: Vec::new(),
            last_night_report: None,
            pending_night_reports: Vec::new(),
            seeding: SeedingState::default(),
        }
    }

    /// Every branch the database's trajectory tables hold for this
    /// collection: the live branches, then the trashed lineages' (see
    /// [`Self::trashed`]).
    pub fn published_branches(&self) -> impl Iterator<Item = &Branch<'state_lf, 'filter_config>> {
        self.branches
            .iter()
            .chain(self.trashed.iter().map(|trashed| &trashed.branch))
    }

    pub fn len(&self) -> usize {
        self.branches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }

    /// Advance the collection by one night — the batch driver of a
    /// [`NightSession`].
    ///
    /// Groups `night_obs` into visits
    /// ([`group_observations_into_visits`]), feeds them in chronological
    /// order to [`NightSession::advance_visit`], then closes the night
    /// ([`NightSession::close`]: N-scan pruning, stale purge, discovery of new
    /// lineages from the unclaimed observations). When `self` is empty (night
    /// 0, or no lineage survived) the visit loop is skipped entirely and every
    /// observation goes to discovery. A caller never special-cases "first
    /// night" vs. "later night".
    ///
    /// Consumes `self`, so the night is advanced without ever copying the
    /// branch set (see [`NightSession::begin`]). A caller that still needs
    /// the previous night's state must `clone()` it first.
    ///
    /// # Arguments
    /// * `night_obs` – This night's observations.
    /// * `obs_dataset`, `kalman_context` – Shared ephemeris/observation
    ///   context, threaded through to both phases.
    /// * `seeding_context` – The seeding's read-only context, for the
    ///   discovery of new lineages.
    /// * `engine_config` – Supplies the branching/pruning parameters
    ///   (`advance_params`), the lineage-filter settings and the HEALPix depth.
    /// * `current_step` – Current night index, for N-scan bookkeeping.
    /// * `night_id` – The night being advanced, when known (see
    ///   [`NightSession::begin`]).
    ///
    /// # Returns
    /// The next `BranchCollection`.
    ///
    /// # Errors
    /// [`EngineError::NightAlreadyClosed`] when `night_id` was already
    /// advanced, or the seeding's error (see [`NightSession::close`]).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_one_night(
        self,
        night_obs: &[&Observation],
        obs_dataset: &ObsDataset,
        engine_config: &'filter_config EngineConfig,
        kalman_context: &'state_lf KalmanContext,
        seeding_context: &SeedingContext,
        current_step: usize,
        night_id: Option<NightId>,
    ) -> Result<Self, EngineError> {
        let _enter = CollectionEvent::span().entered();

        CollectionEvent::Start.emit();
        CollectionEvent::InputSummary {
            n_observations: night_obs.len(),
            current_step,
        }
        .emit();

        let spatial_binner = HealpixBinner::new(engine_config.healpix_depth);
        let params = &engine_config.advance_params;
        let starts_empty = self.branches.is_empty();
        let mut session = NightSession::begin(self, night_id, current_step)?;

        if starts_empty {
            CollectionEvent::SkipPropagation.emit();
        } else {
            CollectionEvent::Advancing.emit();
            let _advance = OrchestrateEvent::span().entered();
            let visits =
                group_observations_into_visits(night_obs, params.visit_epoch_tolerance_days);
            let n_visits = visits.len();
            OrchestrateEvent::VisitSummary { n_visits }.emit();
            let visit_progress_modulo = (n_visits / 100).max(1);
            for (visit_index, visit) in visits.iter().enumerate() {
                if visit_index % visit_progress_modulo == 0 {
                    OrchestrateEvent::VisitProgress {
                        visit_index,
                        n_visits,
                    }
                    .emit();
                }
                session.advance_visit(visit, obs_dataset, kalman_context, params, &spatial_binner);
            }
        }

        CollectionEvent::SeedingNewLineages.emit();
        let next = session.close(night_obs, kalman_context, seeding_context, engine_config)?;

        CollectionEvent::End {
            n_branches: next.branches.len(),
        }
        .emit();
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topocentric_kf::branching::{
        BranchId,
        lifecycle::{CommandOutcome, LifecycleMark},
        night_report::{AlertCounts, LineageNightUpdate},
    };

    /// Branch-free snapshot carrying distinctive values in every other field.
    fn sample_snapshot() -> BranchCollectionSnapshot {
        BranchCollectionSnapshot {
            branches: Vec::new(),
            last_night_consumed_then_pruned_ids: HashSet::from([3, 9]),
            current_step: 12,
            ids: IdCounters {
                next_branch_id: 1_000,
                next_lineage_id: 77,
            },
            last_closed_night_id: Some(60_312),
            run_id: Some(RunId(0xfeed)),
            trashed: Vec::new(),
            pending_command_outcomes: vec![AppliedCommand {
                command_id: 42,
                outcome: CommandOutcome::Reactivated,
                applied_at: LifecycleMark::new(11, Some(NightId(60_311))),
            }],
            pending_night_reports: vec![NightReport {
                night_id: Some(60_311),
                step: 11,
                n_visits: 40,
                lineages: vec![LineageNightUpdate {
                    lineage_id: 76,
                    lineage_designation: BranchId("L76".into()),
                    is_new: true,
                }],
                n_trashed: 2,
                n_reactivated: 1,
                alerts: AlertCounts {
                    n_received: 9,
                    n_accepted: 5,
                    n_rejected_no_object: 1,
                    n_rejected_cut: 1,
                    n_rejected_unconvertible: 0,
                    n_rejected_duplicate: 1,
                    n_late: 1,
                },
            }],
            seeding: SeedingStateSnapshot::default(),
        }
    }

    fn assert_same(a: &BranchCollectionSnapshot, b: &BranchCollectionSnapshot) {
        assert_eq!(a.branches.len(), b.branches.len());
        assert_eq!(
            a.last_night_consumed_then_pruned_ids,
            b.last_night_consumed_then_pruned_ids
        );
        assert_eq!(a.current_step, b.current_step);
        assert_eq!(a.ids, b.ids);
        assert_eq!(a.last_closed_night_id, b.last_closed_night_id);
        assert_eq!(a.run_id, b.run_id);
        assert_eq!(a.trashed.len(), b.trashed.len());
        assert_eq!(a.pending_command_outcomes, b.pending_command_outcomes);
        assert_eq!(a.pending_night_reports, b.pending_night_reports);
    }

    #[test]
    fn the_header_carries_the_magic_and_the_version() {
        let header = snapshot_header();
        assert!(check_snapshot_header(&header).is_ok());
        assert_eq!(&header[..8], &SNAPSHOT_MAGIC);
        assert_eq!(&header[12..], &[0; 4], "padding must be zeroed");
    }

    #[test]
    fn bytes_without_magic_are_refused() {
        for bytes in [&[][..], &[0xAB; 64][..]] {
            assert!(matches!(
                decode_snapshot(bytes),
                Err(SnapshotError::NotASnapshot)
            ));
        }
    }

    #[test]
    fn magic_with_short_header_is_truncated() {
        let header = snapshot_header();
        for len in [SNAPSHOT_MAGIC.len(), SNAPSHOT_HEADER_LEN - 1] {
            assert!(matches!(
                check_snapshot_header(&header[..len]),
                Err(SnapshotError::TruncatedHeader)
            ));
        }
    }

    #[test]
    fn another_version_is_refused() {
        let mut header = snapshot_header();
        header[8..12].copy_from_slice(&(SNAPSHOT_VERSION - 1).to_le_bytes());
        assert!(matches!(
            decode_snapshot(&header),
            Err(SnapshotError::UnsupportedVersion(v)) if v == SNAPSHOT_VERSION - 1
        ));
    }

    /// `bytes` copied to a 16-byte-aligned buffer, as a memory map is.
    fn aligned(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
        let mut out = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        out.extend_from_slice(bytes);
        out
    }

    #[test]
    fn a_snapshot_round_trips_through_encoding() {
        let snapshot = sample_snapshot();
        let bytes = encode_snapshot_into(&snapshot, Vec::new()).unwrap();
        assert!(check_snapshot_header(&bytes).is_ok());
        assert_same(&decode_snapshot(&aligned(&bytes)).unwrap(), &snapshot);
    }

    #[test]
    fn the_payload_follows_the_header_unchanged() {
        let snapshot = sample_snapshot();
        let bytes = encode_snapshot_into(&snapshot, Vec::new()).unwrap();
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&snapshot).unwrap();
        assert_eq!(&bytes[..SNAPSHOT_HEADER_LEN], &snapshot_header());
        assert_eq!(&bytes[SNAPSHOT_HEADER_LEN..], &payload[..]);
    }

    #[test]
    fn is_night_closed_compares_with_the_last_closed_night() {
        let mut collection = BranchCollection::empty();
        assert!(!collection.is_night_closed(NightId(0)));
        collection.last_closed_night_id = Some(NightId(10));
        assert!(collection.is_night_closed(NightId(9)));
        assert!(collection.is_night_closed(NightId(10)));
        assert!(!collection.is_night_closed(NightId(11)));
    }
}
