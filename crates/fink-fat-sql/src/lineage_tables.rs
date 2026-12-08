//! Everything a write of the trajectory tables also writes, in its own
//! transaction: the lineage lifecycle ([`crate::lifecycle`]), the reports of
//! the nights being published ([`crate::nights`]) and the per-lineage
//! overview ([`crate::overview`]).
//!
//! One entry point, [`write_lineage_tables`], called by every writer of the
//! trajectory tables — the nightly delta, the full rewrite, the reset
//! ([`crate::night_sync`]) and `convert` ([`crate::write_bulk_tables`]) — so
//! none of them can forget a table.

use fink_fat_engine::{
    engine_config::lifecycle_config::LifecycleConfig, topocentric_kf::branching::BranchCollection,
};
use postgres::GenericClient;

use crate::{
    SqlError,
    lifecycle::{LifecycleSync, StatusWrite, write_lifecycle},
    nights::{NightRows, write_night_rows},
    overview::refresh_lineage_overview,
};

/// What [`write_lineage_tables`] writes, built from the engine's state
/// before the transaction opens.
#[derive(Debug, Default)]
pub struct LineageSync {
    /// `lineage_status` rows and admin-command outcomes.
    pub lifecycle: LifecycleSync,
    /// Rows of the night reports waiting in the collection
    /// ([`BranchCollection::pending_night_reports`]).
    pub nights: NightRows,
}

impl LineageSync {
    /// The lineage writes of `collection`.
    ///
    /// # Arguments
    /// * `collection` – The engine's state being published.
    /// * `config` – The class thresholds of `lineage_status`.
    pub fn of(collection: &BranchCollection, config: &LifecycleConfig) -> Self {
        Self {
            lifecycle: LifecycleSync::of(collection, config),
            nights: NightRows::of(&collection.pending_night_reports),
        }
    }
}

/// Write `sync` in the transaction of a write of the trajectory tables,
/// after the trajectory tables themselves:
///
/// 1. `lineage_status` and the admin-command outcomes
///    ([`write_lifecycle`], by difference or replaced, see [`StatusWrite`]);
/// 2. `night_summary` and `night_lineage_updates` ([`write_night_rows`],
///    nights already written kept);
/// 3. `lineage_overview`, recomputed from `branches` and `lineage_status`
///    ([`refresh_lineage_overview`]).
///
/// # Arguments
/// * `client` – The transaction of the write.
/// * `sync` – What to write.
/// * `mode` – How to write `lineage_status`.
///
/// # Errors
/// [`SqlError::Postgres`] on statement failure: the caller's transaction
/// is then dropped with the rest of the write.
pub fn write_lineage_tables(
    client: &mut impl GenericClient,
    sync: &LineageSync,
    mode: StatusWrite,
) -> Result<(), SqlError> {
    write_lifecycle(client, &sync.lifecycle, mode)?;
    write_night_rows(client, &sync.nights)?;
    refresh_lineage_overview(client)?;
    Ok(())
}
