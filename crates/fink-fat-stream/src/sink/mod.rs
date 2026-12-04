//! [`SqlSink`]: writes the driver's results to the explorer's Postgres
//! database, without ever holding the tracker back.
//!
//! # What goes where
//!
//! | Data | When | How |
//! |------|------|-----|
//! | accepted alerts → `observations` | every source batch | queued in the [`SqlOutbox`], [flushed](SqlSink::flush) idempotently when Postgres is reachable |
//! | archived trajectories → `archived_trajectories` | every night close | same queue |
//! | live and trashed branches → the 6 trajectory tables, lineage classes → `lineage_status`, outcomes of applied admin commands → `lineage_admin_commands` | every night close | [`SqlSink::sync_night`]: delta, or full rewrite / reset on request ([`fink_fat_sql::night_sync`]) |
//! | pending admin commands ← `lineage_admin_commands` | every night open | [`SqlSink::fetch_admin_commands`], best effort |
//!
//! # Never blocking the tracker
//!
//! The tracker's own state (snapshot, archive log, night journal) is its
//! source of truth; the database is a view of it for the explorer. So:
//!
//! * nothing is written to Postgres synchronously with tracking — rows go
//!   to the durable [`SqlOutbox`] first;
//! * a Postgres failure is **reported, never propagated**: the flush and
//!   sync outcomes ([`FlushOutcome`], [`SyncOutcome`]) carry the error for
//!   the driver to log and count; only local I/O errors (the outbox file)
//!   are errors;
//! * after a failure, flushes are spaced by an exponential [`Backoff`], and
//!   the connection is re-established from scratch.
//!
//! # Catching up
//!
//! * **Observations and archives**: everything queued stays in the outbox
//!   until a flush succeeds — through restarts, for as long as the outage
//!   lasts.
//! * **Trajectories**: each sync compares the tables with the collection
//!   (or rebuilds them), so only the latest state matters. A failed sync is
//!   not retried during the night (the branches are inside the open night by
//!   then); the next close, or the next start-up (the driver syncs its idle
//!   collection before resuming a night), syncs the newer state.
//!   `fink_fat_sync_state` tells whether a sync is needed, and whether a
//!   delta is possible ([`sync_state::plan_sync`]).
//!
//! # Another run in the database
//!
//! The tables record the tracking run that wrote them. A sync from an
//! engine that does not continue it (a storage started again from scratch,
//! an older snapshot, another engine) is refused with
//! [`SinkFailure::Diverged`], at every close and start-up, until `fink-fat
//! db adopt-run` requests a reset: the next sync then resets the engine
//! tables to this run, reading its whole archive back from the archive log
//! ([`SyncKind::Reset`]). Meanwhile the outbox keeps being flushed: alerts
//! are the same for every run, and the archived trajectories inserted are
//! rewritten by the reset.
//!
//! # Ordering constraint
//!
//! `branch_observations.obs_id` references `observations(id)`: the caller
//! forces a [flush](SqlSink::flush) right before each
//! [sync](SqlSink::sync_night), which refuses to run while rows are still
//! pending — so every observation a branch references is in the database.

pub mod backoff;
pub mod outbox;
pub mod rows;

use std::time::{Duration, Instant};

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::{
    engine_config::lifecycle_config::LifecycleConfig,
    topocentric_kf::branching::{AdminCommand, ArchivedTrajectory, Branch, BranchCollection},
};
use fink_fat_io::archive;
use fink_fat_sql::{
    SqlError,
    build::{TrajectoryRows, build_archived_rows, referenced_obs_ids},
    delta, incremental, lifecycle,
    lineage_tables::LineageSync,
    night_sync::{self, DeltaCounts},
    rows::ObservationRow,
    schema,
    sync_state::{self, Divergence, EngineMark, RunPosition, SyncPlan, SyncRecord},
};
use postgres::Client;
use thiserror::Error;

pub use backoff::Backoff;
pub use outbox::{OutboxEntry, SQL_OUTBOX_FILENAME, SqlOutbox};
pub use rows::observation_row;

use crate::{config::DatabaseConfig, error::Result};

/// Why a flush or a sync did not go through. Reported, not propagated (see
/// the [module doc](self#never-blocking-the-tracker)).
#[derive(Debug, Error)]
pub enum SinkFailure {
    /// Connecting, or a statement, failed.
    #[error(transparent)]
    Sql(#[from] SqlError),
    /// Some observations the branches to write reference are not in
    /// `observations` (e.g. the table was emptied by hand):
    /// `branch_observations`' foreign key would fail. Needs the missing
    /// rows to recover.
    #[error("{missing} observations referenced by the branches are missing from `observations`")]
    MissingObservations {
        /// How many referenced ids are missing.
        missing: usize,
    },
    /// The outbox still holds rows (its last flush failed):
    /// `branch_observations`' foreign key needs them in the database first.
    #[error("the SQL outbox is not flushed; the sync waits for the rows to reach Postgres")]
    PendingRows,
    /// The engine does not continue the tracking run the tables hold (see
    /// the [module doc](self#another-run-in-the-database)): nothing written.
    #[error(
        "{0}: trajectory tables left untouched; run `fink-fat db adopt-run` to reset them to \
         this engine's run"
    )]
    Diverged(Divergence),
    /// The collection has no run id (built by hand rather than loaded with
    /// `fink_fat_io::snapshot::load_or_start`): its ids cannot be checked
    /// against the tables'.
    #[error("the collection has no tracking run id; refusing to sync it")]
    NoRunId,
    /// Reading the run's archive log for a reset failed.
    #[error("cannot read the archive log for a reset: {0}")]
    Archive(#[from] fink_fat_io::IoError),
}

impl From<postgres::Error> for SinkFailure {
    fn from(e: postgres::Error) -> Self {
        Self::Sql(SqlError::Postgres(e))
    }
}

/// What [`SqlSink::flush`] did.
#[derive(Debug)]
pub enum FlushOutcome {
    /// Nothing was pending.
    Empty,
    /// Something is pending, but the backoff forbids an attempt yet.
    Deferred,
    /// Everything pending was inserted (rows already present skipped).
    Flushed {
        /// Rows inserted into `observations`.
        n_observations: u64,
        /// Rows inserted into `archived_trajectories`.
        n_archived: u64,
    },
    /// The attempt failed; the rows stay queued.
    Failed {
        /// Why.
        failure: SinkFailure,
        /// No new attempt before this long.
        retry_in: Duration,
    },
}

/// How [`SqlSink::sync_night`] wrote the trajectory tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncKind {
    /// Only the night's changes ([`night_sync::apply_night_delta`]).
    Delta(DeltaCounts),
    /// Every row rewritten, as requested by `fink-fat db resync`
    /// ([`night_sync::rewrite_trajectory_tables`]).
    Full,
    /// The engine tables reset to this engine's run, as requested by
    /// `fink-fat db adopt-run` ([`night_sync::reset_to_run`]).
    Reset,
}

/// What [`SqlSink::sync_night`] did.
#[derive(Debug)]
pub enum SyncOutcome {
    /// The database already holds this night's (or a later) state, or no
    /// night was ever closed.
    UpToDate,
    /// The trajectory tables now hold the collection.
    Synced {
        /// Delta or full rebuild.
        kind: SyncKind,
        /// Rows of `branches` after the sync.
        n_branches: usize,
        /// Wall-clock time of the sync.
        duration: Duration,
    },
    /// The flush or the sync failed; retried at the next close or start-up.
    Failed(SinkFailure),
}

/// The Postgres writer of the driver (see the [module doc](self)).
pub struct SqlSink {
    /// Connection string, never logged.
    url: String,
    /// Connection timeout, backoff bounds.
    config: DatabaseConfig,
    /// The run's archive log, read back for a reset
    /// ([`SyncKind::Reset`]).
    archive_path: Utf8PathBuf,
    /// Rows waiting for Postgres.
    outbox: SqlOutbox,
    /// Live connection, `None` until the first attempt or after a failure.
    client: Option<Client>,
    /// Spacing of flush attempts after failures.
    backoff: Backoff,
}

impl SqlSink {
    /// Sink writing to the database of `config`, queueing in the outbox at
    /// `outbox_path` (opened — and its pending rows loaded — now). No
    /// connection is made before the first flush.
    ///
    /// # Arguments
    /// * `config` – The `database:` configuration.
    /// * `outbox_path` – The SQL outbox file.
    /// * `archive_path` – The run's archive log, only read for a reset.
    ///
    /// # Errors
    /// No database URL configured (see [`DatabaseConfig::resolve_url`]), or
    /// the outbox cannot be opened.
    pub fn open(
        config: &DatabaseConfig,
        outbox_path: &Utf8Path,
        archive_path: &Utf8Path,
    ) -> Result<Self> {
        let (min, max) = config.flush_backoff();
        Ok(Self {
            url: config.resolve_url()?,
            config: config.clone(),
            archive_path: archive_path.to_owned(),
            outbox: SqlOutbox::open(outbox_path)?,
            client: None,
            backoff: Backoff::new(min, max),
        })
    }

    /// Queue `rows` for `observations` (buffered, see [`Self::sync_outbox`]).
    ///
    /// # Errors
    /// Local I/O error on the outbox.
    pub fn queue_observations(&mut self, rows: Vec<ObservationRow>) -> Result<()> {
        self.outbox.append(OutboxEntry::Observations(rows))
    }

    /// Queue `archived` for `archived_trajectories` (buffered).
    ///
    /// # Errors
    /// Local I/O error on the outbox.
    pub fn queue_archived(&mut self, archived: Vec<ArchivedTrajectory>) -> Result<()> {
        self.outbox.append(OutboxEntry::Archived(archived))
    }

    /// Make everything queued durable (fsync of the outbox).
    ///
    /// # Errors
    /// Local I/O error on the outbox.
    pub fn sync_outbox(&mut self) -> Result<()> {
        self.outbox.sync()
    }

    /// Whether rows are waiting for Postgres.
    pub fn has_pending(&self) -> bool {
        !self.outbox.is_empty()
    }

    /// Try to insert everything queued, in one transaction.
    ///
    /// # Steps
    /// 1. Nothing pending → [`FlushOutcome::Empty`]; backoff not elapsed
    ///    (and not `force`d) → [`FlushOutcome::Deferred`].
    /// 2. Connect if needed (creating the tables on a fresh connection,
    ///    idempotently), insert every pending entry in append order
    ///    ([`incremental`]), commit.
    /// 3. On success, empty the outbox and reset the backoff; on failure,
    ///    drop the connection and back off.
    ///
    /// # Arguments
    /// * `now` – Current instant, for the backoff.
    /// * `force` – Ignore the backoff (a night close needs the flush before
    ///   its sync).
    ///
    /// # Errors
    /// Only a local I/O error emptying the outbox after a successful
    /// insert (harmless to retry: the inserts are idempotent). Postgres
    /// failures are in [`FlushOutcome::Failed`].
    pub fn flush(&mut self, now: Instant, force: bool) -> Result<FlushOutcome> {
        if self.outbox.is_empty() {
            return Ok(FlushOutcome::Empty);
        }
        if !force && !self.backoff.ready(now) {
            return Ok(FlushOutcome::Deferred);
        }
        let inserted = connect_if_needed(&mut self.client, &self.url, &self.config)
            .and_then(|client| insert_pending(client, self.outbox.pending()));
        match inserted {
            Ok((n_observations, n_archived)) => {
                self.outbox.clear()?;
                self.backoff.succeeded();
                Ok(FlushOutcome::Flushed {
                    n_observations,
                    n_archived,
                })
            }
            Err(failure) => {
                self.client = None;
                let retry_in = self.backoff.failed(now);
                Ok(FlushOutcome::Failed { failure, retry_in })
            }
        }
    }

    /// Bring the database's trajectory tables to `collection`'s state, if
    /// they are behind.
    ///
    /// **Precondition**: the outbox is flushed — the foreign key of
    /// `branch_observations` needs every observation in the database. The
    /// caller runs a forced [`Self::flush`] first (and records its
    /// outcome); this method only checks it succeeded.
    ///
    /// # Steps
    /// 1. No night closed in `collection` → [`SyncOutcome::UpToDate`].
    /// 2. Rows still pending → [`SyncOutcome::Failed`] with
    ///    [`SinkFailure::PendingRows`].
    /// 3. Read `fink_fat_sync_state` and choose
    ///    ([`sync_state::plan_sync`]): the engine does not continue the
    ///    recorded run → [`SinkFailure::Diverged`], or a reset if one was
    ///    requested; already at or after the collection's last closed night
    ///    → [`SyncOutcome::UpToDate`]; otherwise a delta, or a full rewrite
    ///    when one was requested.
    /// 4. **Delta**: read the tables' branch index
    ///    ([`night_sync::read_branch_index`]), compute the delta
    ///    ([`delta::night_delta`]), build the rows of the created branches
    ///    and apply it ([`night_sync::apply_night_delta`]).
    ///    **Full**: build the rows of every branch and rewrite the tables
    ///    with them ([`night_sync::rewrite_trajectory_tables`]).
    ///    **Reset**: the same, plus the run's whole archive read back from
    ///    the archive log ([`night_sync::reset_to_run`]).
    ///
    ///    Either way, the rows are built from the `(night_id, mjd_tt)` of
    ///    the observations they reference ([`night_sync::fetch_obs_index`]),
    ///    and the sync fails if some are missing.
    ///
    /// Blocks for the duration of the sync (minutes at LSST scale for a full
    /// rewrite): called at a night close, when no alert is expected.
    ///
    /// Every write also, in the same transaction, brings `lineage_status`
    /// to the collection's lineage classes and trash, records the outcomes
    /// of the admin commands the engine applied, writes its pending night
    /// reports and recomputes `lineage_overview`
    /// ([`lineage_tables::write_lineage_tables`](fink_fat_sql::lineage_tables::write_lineage_tables)).
    ///
    /// # Arguments
    /// * `collection` – The state to publish, with its last closed night.
    /// * `lifecycle_config` – The lineage class thresholds.
    ///
    /// # Returns
    /// The outcome; Postgres failures are in [`SyncOutcome::Failed`], never
    /// an error.
    pub fn sync_night(
        &mut self,
        collection: &BranchCollection<'_, '_>,
        lifecycle_config: &LifecycleConfig,
    ) -> SyncOutcome {
        let Some(night_id) = collection.last_closed_night_id else {
            return SyncOutcome::UpToDate;
        };
        if self.has_pending() {
            return SyncOutcome::Failed(SinkFailure::PendingRows);
        }
        let started = Instant::now();
        let synced =
            connect_if_needed(&mut self.client, &self.url, &self.config).and_then(|client| {
                sync_collection(
                    client,
                    collection,
                    lifecycle_config,
                    i64::from(night_id.0),
                    &self.archive_path,
                )
            });
        match synced {
            Ok(Some((kind, n_branches))) => SyncOutcome::Synced {
                kind,
                n_branches,
                duration: started.elapsed(),
            },
            Ok(None) => SyncOutcome::UpToDate,
            Err(failure) => {
                self.client = None;
                SyncOutcome::Failed(failure)
            }
        }
    }

    /// The pending admin commands on trashed lineages
    /// ([`lifecycle::fetch_pending_commands`]), read when a night opens so
    /// the engine applies them before its first visit.
    ///
    /// Best effort, like every database access of the sink: one attempt,
    /// the connection opened if needed. A command not read now stays
    /// pending and is read at the next night's opening.
    ///
    /// # Errors
    /// [`SinkFailure`] when Postgres is unreachable or refuses the query
    /// (the connection is dropped, reopened at the next access).
    pub fn fetch_admin_commands(&mut self) -> std::result::Result<Vec<AdminCommand>, SinkFailure> {
        let fetched = connect_if_needed(&mut self.client, &self.url, &self.config)
            .and_then(|client| Ok(lifecycle::fetch_pending_commands(client)?));
        if fetched.is_err() {
            self.client = None;
        }
        fetched
    }
}

/// The open connection in `client`, opening one (and creating the tables)
/// if there is none.
///
/// A new connection runs [`schema::migrate`] once: it brings every table to
/// this binary's schema version, creating them on a fresh (or wiped)
/// database, so none needs a prior `convert`; a no-op beyond two short
/// queries otherwise.
fn connect_if_needed<'c>(
    client: &'c mut Option<Client>,
    url: &str,
    config: &DatabaseConfig,
) -> std::result::Result<&'c mut Client, SinkFailure> {
    if client.is_none() {
        let mut fresh = fink_fat_sql::connect(url, Some(config.connect_timeout()))?;
        schema::migrate(&mut fresh)?;
        *client = Some(fresh);
    }
    Ok(client.as_mut().expect("connected above"))
}

/// Insert every entry of `pending`, in order, in one transaction.
///
/// # Returns
/// Rows inserted into `observations` and into `archived_trajectories`.
fn insert_pending(
    client: &mut Client,
    pending: &[OutboxEntry],
) -> std::result::Result<(u64, u64), SinkFailure> {
    let mut transaction = client.transaction()?;
    let (mut n_observations, mut n_archived) = (0, 0);
    for entry in pending {
        match entry {
            OutboxEntry::Observations(rows) => {
                n_observations += incremental::insert_observations(&mut transaction, rows)?;
            }
            OutboxEntry::Archived(trajectories) => {
                let rows = build_archived_rows(trajectories);
                n_archived += incremental::insert_archived(&mut transaction, &rows)?;
            }
        }
    }
    transaction.commit()?;
    Ok((n_observations, n_archived))
}

/// Steps 3–4 of [`SqlSink::sync_night`].
///
/// # Returns
/// `Some((kind, n_branches))` after a sync, `None` when the database was
/// already up to date.
fn sync_collection(
    client: &mut Client,
    collection: &BranchCollection<'_, '_>,
    lifecycle_config: &LifecycleConfig,
    night_id: i64,
    archive_path: &Utf8Path,
) -> std::result::Result<Option<(SyncKind, usize)>, SinkFailure> {
    let run = RunPosition {
        run_id: collection.run_id.ok_or(SinkFailure::NoRunId)?,
        ids: collection.ids,
    };
    let state = sync_state::read_sync_state(client)?;
    let published: Vec<&Branch> = collection.published_branches().collect();
    let record = SyncRecord {
        last_synced_night: Some(night_id),
        n_branches: published.len() as i64,
        n_lineages: delta::lineage_count(published.iter().copied()) as i64,
        run: Some(run),
    };
    let lineage = || LineageSync::of(collection, lifecycle_config);
    let kind = match sync_state::plan_sync(state.as_ref(), &EngineMark { run, night_id }) {
        SyncPlan::UpToDate => return Ok(None),
        SyncPlan::Diverged(divergence) => return Err(SinkFailure::Diverged(divergence)),
        SyncPlan::Delta => {
            let index = night_sync::read_branch_index(client)?;
            let delta = delta::night_delta(&index, published.iter().copied());
            let rows = build_rows(client, &delta.created)?;
            SyncKind::Delta(night_sync::apply_night_delta(
                client,
                &delta,
                &rows,
                &lineage(),
                &record,
            )?)
        }
        SyncPlan::Full => {
            let rows = build_rows(client, &published)?;
            night_sync::rewrite_trajectory_tables(client, &rows, &lineage(), &record)?;
            SyncKind::Full
        }
        SyncPlan::Reset => {
            let rows = build_rows(client, &published)?;
            let archived = build_archived_rows(&archive::read_log(archive_path)?);
            night_sync::reset_to_run(client, &rows, &archived, &lineage(), &record)?;
            SyncKind::Reset
        }
    };
    Ok(Some((kind, published.len())))
}

/// The trajectory-table rows of `branches`, their statistics computed from
/// the observations already in the database.
///
/// # Errors
/// [`SinkFailure::MissingObservations`] when some referenced observation is
/// not in `observations`; [`SinkFailure::Sql`] on query failure or when a
/// bank cannot be numbered ([`SqlError::HypothesisIdOverflow`]).
fn build_rows(
    client: &mut Client,
    branches: &[&Branch<'_, '_>],
) -> std::result::Result<TrajectoryRows, SinkFailure> {
    let ids = referenced_obs_ids(branches);
    let obs_index = night_sync::fetch_obs_index(client, &ids)?;
    let missing = ids.len() - obs_index.len();
    if missing > 0 {
        return Err(SinkFailure::MissingObservations { missing });
    }
    Ok(TrajectoryRows::build_for(branches, &obs_index)?)
}
