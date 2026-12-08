//! `night_summary` and `night_lineage_updates`: what happened during each
//! night the streaming pipeline published.
//!
//! The rows come from the engine's [`NightReport`]s, which wait in the
//! collection's pending list until a sync writes them
//! ([`BranchCollection::pending_night_reports`]). The sync that publishes a
//! night writes them in its own transaction; a night already in
//! `night_summary` is left untouched (`ON CONFLICT DO NOTHING`), so writing
//! the same reports again — after a crash that lost the clearing of the
//! pending list — changes nothing. These tables are history: no sync, reset
//! or `convert` deletes from them.
//!
//! [`BranchCollection::pending_night_reports`]: fink_fat_engine::topocentric_kf::branching::BranchCollection::pending_night_reports

use fink_fat_engine::topocentric_kf::branching::NightReport;
use postgres::GenericClient;

use crate::{
    SqlError,
    rows::{NightLineageUpdateRow, NightSummaryRow},
};

/// Insert of `night_summary` rows, one array per column; a night already
/// written is kept.
const INSERT_SUMMARIES: &str = "INSERT INTO night_summary (night_id, n_received, n_accepted, \
     n_rejected_no_object, n_rejected_cut, n_rejected_unconvertible, n_rejected_duplicate, \
     n_late, n_visits, n_lineages_updated, n_new_lineages, n_trashed, n_reactivated, synced_at) \
     SELECT *, now() FROM unnest($1::bigint[], $2::bigint[], $3::bigint[], $4::bigint[], \
     $5::bigint[], $6::bigint[], $7::bigint[], $8::bigint[], $9::bigint[], $10::bigint[], \
     $11::bigint[], $12::bigint[], $13::bigint[]) \
     ON CONFLICT (night_id) DO NOTHING";

/// Insert of `night_lineage_updates` rows, one array per column; a row
/// already written is kept.
const INSERT_LINEAGE_UPDATES: &str = "INSERT INTO night_lineage_updates (night_id, lineage_id, \
     lineage_designation, is_new) \
     SELECT * FROM unnest($1::bigint[], $2::bigint[], $3::text[], $4::boolean[]) \
     ON CONFLICT (night_id, lineage_id) DO NOTHING";

/// The rows of a set of night reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NightRows {
    /// One `night_summary` row per report.
    pub summaries: Vec<NightSummaryRow>,
    /// The `night_lineage_updates` rows of every report.
    pub lineage_updates: Vec<NightLineageUpdateRow>,
}

impl NightRows {
    /// The rows of `reports`, in order. A report without a night (advanced
    /// without a name) has no row: the tables are keyed by night. Pure.
    pub fn of(reports: &[NightReport]) -> Self {
        let mut rows = Self::default();
        for report in reports {
            let Some(night_id) = report.night_id.map(i64::from) else {
                continue;
            };
            let alerts = &report.alerts;
            let count = |n: u64| n as i64;
            rows.summaries.push(NightSummaryRow {
                night_id,
                n_received: count(alerts.n_received),
                n_accepted: count(alerts.n_accepted),
                n_rejected_no_object: count(alerts.n_rejected_no_object),
                n_rejected_cut: count(alerts.n_rejected_cut),
                n_rejected_unconvertible: count(alerts.n_rejected_unconvertible),
                n_rejected_duplicate: count(alerts.n_rejected_duplicate),
                n_late: count(alerts.n_late),
                n_visits: report.n_visits as i64,
                n_lineages_updated: report.n_lineages_updated() as i64,
                n_new_lineages: report.n_new_lineages() as i64,
                n_trashed: report.n_trashed as i64,
                n_reactivated: report.n_reactivated as i64,
            });
            rows.lineage_updates
                .extend(report.lineages.iter().map(|update| NightLineageUpdateRow {
                    night_id,
                    lineage_id: update.lineage_id as i64,
                    lineage_designation: update.lineage_designation.0.clone(),
                    is_new: update.is_new,
                }));
        }
        rows
    }
}

/// Write `rows`, keeping any night already written (see the
/// [module doc](self)).
///
/// # Arguments
/// * `client` – The transaction of the sync publishing the nights.
/// * `rows` – See [`NightRows::of`].
///
/// # Errors
/// [`SqlError::Postgres`] on statement failure.
pub fn write_night_rows(client: &mut impl GenericClient, rows: &NightRows) -> Result<(), SqlError> {
    if !rows.summaries.is_empty() {
        let column =
            |f: fn(&NightSummaryRow) -> i64| -> Vec<i64> { rows.summaries.iter().map(f).collect() };
        client.execute(
            INSERT_SUMMARIES,
            &[
                &column(|r| r.night_id),
                &column(|r| r.n_received),
                &column(|r| r.n_accepted),
                &column(|r| r.n_rejected_no_object),
                &column(|r| r.n_rejected_cut),
                &column(|r| r.n_rejected_unconvertible),
                &column(|r| r.n_rejected_duplicate),
                &column(|r| r.n_late),
                &column(|r| r.n_visits),
                &column(|r| r.n_lineages_updated),
                &column(|r| r.n_new_lineages),
                &column(|r| r.n_trashed),
                &column(|r| r.n_reactivated),
            ],
        )?;
    }
    if !rows.lineage_updates.is_empty() {
        let updates = &rows.lineage_updates;
        let night_ids: Vec<i64> = updates.iter().map(|r| r.night_id).collect();
        let lineage_ids: Vec<i64> = updates.iter().map(|r| r.lineage_id).collect();
        let designations: Vec<&str> = updates
            .iter()
            .map(|r| r.lineage_designation.as_str())
            .collect();
        let is_new: Vec<bool> = updates.iter().map(|r| r.is_new).collect();
        client.execute(
            INSERT_LINEAGE_UPDATES,
            &[&night_ids, &lineage_ids, &designations, &is_new],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fink_fat_engine::topocentric_kf::branching::{AlertCounts, BranchId, LineageNightUpdate};

    use super::*;

    fn report(night_id: Option<u32>) -> NightReport {
        NightReport {
            night_id,
            step: 4,
            n_visits: 12,
            lineages: vec![
                LineageNightUpdate {
                    lineage_id: 3,
                    lineage_designation: BranchId("L3".into()),
                    is_new: false,
                },
                LineageNightUpdate {
                    lineage_id: 8,
                    lineage_designation: BranchId("L8".into()),
                    is_new: true,
                },
            ],
            n_trashed: 1,
            n_reactivated: 2,
            alerts: AlertCounts {
                n_received: 10,
                n_accepted: 6,
                n_rejected_no_object: 1,
                n_rejected_cut: 1,
                n_rejected_unconvertible: 0,
                n_rejected_duplicate: 1,
                n_late: 1,
            },
        }
    }

    #[test]
    fn a_report_gives_one_summary_and_one_row_per_lineage() {
        let rows = NightRows::of(&[report(Some(60_100))]);
        assert_eq!(
            rows.summaries,
            [NightSummaryRow {
                night_id: 60_100,
                n_received: 10,
                n_accepted: 6,
                n_rejected_no_object: 1,
                n_rejected_cut: 1,
                n_rejected_unconvertible: 0,
                n_rejected_duplicate: 1,
                n_late: 1,
                n_visits: 12,
                n_lineages_updated: 1,
                n_new_lineages: 1,
                n_trashed: 1,
                n_reactivated: 2,
            }]
        );
        let lineages: Vec<(i64, i64, bool)> = rows
            .lineage_updates
            .iter()
            .map(|r| (r.night_id, r.lineage_id, r.is_new))
            .collect();
        assert_eq!(lineages, [(60_100, 3, false), (60_100, 8, true)]);
    }

    #[test]
    fn a_report_without_a_night_has_no_row() {
        let rows = NightRows::of(&[report(None), report(Some(60_101))]);
        assert_eq!(rows.summaries.len(), 1);
        assert!(rows.lineage_updates.iter().all(|r| r.night_id == 60_101));
    }
}
