//! The per-night tables (`night_summary`, `night_lineage_updates`) and
//! `lineage_overview`, as the streaming pipeline publishes them.
//!
//! * [`every_published_night_has_its_report`]: a whole replay writes one
//!   `night_summary` row per closed night, whose alert counts add up to the
//!   driver's, and one `night_lineage_updates` row per lineage extended or
//!   seeded; `lineage_overview` names the engine's best branch of every
//!   lineage.
//! * [`an_interrupted_night_publishes_the_same_reports`]: killed mid-night
//!   (some alerts journaled but not acknowledged), then restarted with the
//!   source redelivering from its last acknowledgement, the driver ends in
//!   the same engine state and publishes the same per-night tables, lineage
//!   status and overview as an uninterrupted run (up to the ids a run
//!   allocates).
//! * [`a_night_already_written_is_kept`]: writing a night's rows again
//!   changes nothing.
//!
//! Needs a throwaway Postgres (see `common::sql`).

mod common;

use std::collections::{BTreeMap, HashMap};

use common::{
    database_url, load_fixture, night_fingerprint, seeding_context,
    sql::{
        connect, database, final_collection, kalman_context, lock_database, night_digests, replay,
        reset_database,
    },
    stream::{engine_config, storage_dir, synthetic_alerts},
};
use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    seeding::SeedingContext,
    topocentric_kf::branching::{
        AlertCounts, BranchId, LineageNightUpdate, NightReport,
        best_branch::{best_index, ranked_llr},
    },
};
use fink_fat_sql::{
    nights::{NightRows, write_night_rows},
    schema,
};
use fink_fat_stream::{AlertRecord, DatabaseConfig, Driver, DriverConfig, ReplaySource};
use photom::observation_dataset::ObsDataset;
use postgres::Client;

/// Every `KNOWN_OBJECT_EVERY`-th alert loses its `DiaObject`, so the
/// rejection counts are not all zero.
const KNOWN_OBJECT_EVERY: usize = 7;

/// Alerts journaled before the crash but not acknowledged, redelivered by
/// the restarted source.
const N_UNACKNOWLEDGED: usize = 3;

/// The fixture's alerts, every [`KNOWN_OBJECT_EVERY`]-th one without a
/// `DiaObject`, in the order a [`ReplaySource`] delivers them.
fn alerts(obs_dataset: &ObsDataset) -> Vec<AlertRecord> {
    let mut alerts: Vec<AlertRecord> = synthetic_alerts(obs_dataset)
        .into_iter()
        .enumerate()
        .map(|(i, alert)| AlertRecord {
            dia_object_id: if i % KNOWN_OBJECT_EVERY == 0 {
                None
            } else {
                alert.dia_object_id
            },
            ..alert
        })
        .collect();
    // `ReplaySource::from_records`'s order, so a slice of it is what the
    // source has left to deliver after some batches.
    alerts.sort_by(|a, b| {
        a.arrival_mjd
            .total_cmp(&b.arrival_mjd)
            .then(a.dia_source_id.cmp(&b.dia_source_id))
    });
    alerts
}

/// A driver replaying `alerts` one per batch into `database`.
fn driver<'a>(
    alerts: Vec<AlertRecord>,
    database: DatabaseConfig,
    ctx: &'a KalmanContext,
    seeding: &'a SeedingContext,
    config: &'a EngineConfig,
) -> Driver<'a, 'a, ReplaySource> {
    let driver_config = DriverConfig {
        database: Some(database),
        ..DriverConfig::default()
    };
    Driver::new(
        ReplaySource::from_records(alerts, 1),
        driver_config,
        ctx,
        seeding,
        config,
    )
    .expect("start driver")
}

/// Every `night_summary` row as `(night_id, counts by fate, visits,
/// lineages updated, new lineages)`, by night.
fn summaries(client: &mut Client) -> Vec<(i64, AlertCounts, i64, i64, i64)> {
    client
        .query(
            "SELECT night_id, n_received, n_accepted, n_rejected_no_object, n_rejected_cut, \
             n_rejected_unconvertible, n_rejected_duplicate, n_late, n_visits, \
             n_lineages_updated, n_new_lineages FROM night_summary ORDER BY night_id",
            &[],
        )
        .expect("read night_summary")
        .iter()
        .map(|row| {
            let count = |i: usize| row.get::<_, i64>(i) as u64;
            (
                row.get(0),
                AlertCounts {
                    n_received: count(1),
                    n_accepted: count(2),
                    n_rejected_no_object: count(3),
                    n_rejected_cut: count(4),
                    n_rejected_unconvertible: count(5),
                    n_rejected_duplicate: count(6),
                    n_late: count(7),
                },
                row.get(8),
                row.get(9),
                row.get(10),
            )
        })
        .collect()
}

#[test]
fn every_published_night_has_its_report() {
    let _database = lock_database();
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "nights"));
    let mut client = connect();
    reset_database(&mut client);
    let stats = replay(alerts, database(&database_url()), &config);

    // One row per closed night, whose counts add up to the driver's.
    let summaries = summaries(&mut client);
    assert_eq!(summaries.len(), stats.n_nights_closed);
    let total = |f: fn(&AlertCounts) -> u64| -> u64 { summaries.iter().map(|s| f(&s.1)).sum() };
    assert_eq!(total(|c| c.n_received), stats.n_received as u64);
    assert_eq!(total(|c| c.n_accepted), stats.n_accepted as u64);
    assert_eq!(
        total(|c| c.n_rejected_no_object),
        stats.n_no_dia_object as u64
    );
    assert!(total(|c| c.n_rejected_no_object) > 0);
    assert_eq!(total(|c| c.n_rejected_cut), stats.n_cut as u64);
    assert_eq!(total(|c| c.n_rejected_duplicate), stats.n_duplicates as u64);
    assert_eq!(total(|c| c.n_late), stats.n_late as u64);
    let n_visits: i64 = summaries.iter().map(|s| s.2).sum();
    assert_eq!(n_visits, stats.n_visits as i64);

    // Each lineage is listed as new the night it was seeded, and only then;
    // every seeded lineage is listed.
    let updates: Vec<(i64, i64, bool)> = client
        .query(
            "SELECT lineage_id, night_id, is_new FROM night_lineage_updates \
             ORDER BY lineage_id, night_id",
            &[],
        )
        .expect("read night_lineage_updates")
        .iter()
        .map(|row| (row.get(0), row.get(1), row.get(2)))
        .collect();
    let mut first_night: HashMap<i64, i64> = HashMap::new();
    for &(lineage_id, night_id, is_new) in &updates {
        let first = *first_night.entry(lineage_id).or_insert(night_id);
        assert_eq!(
            is_new,
            night_id == first,
            "lineage {lineage_id}, night {night_id}"
        );
    }
    let ctx = kalman_context(&config);
    let collection = final_collection(&ctx, &config);
    let n_new: i64 = summaries.iter().map(|s| s.4).sum();
    assert_eq!(n_new, collection.ids.next_lineage_id as i64);
    assert_eq!(first_night.len() as u64, collection.ids.next_lineage_id);
    for (night_id, _, _, n_updated, n_new) in &summaries {
        let of_night = |new: bool| {
            updates
                .iter()
                .filter(|&&(_, night, is_new)| night == *night_id && is_new == new)
                .count() as i64
        };
        assert_eq!((of_night(false), of_night(true)), (*n_updated, *n_new));
    }
    assert!(
        updates.iter().any(|&(_, _, is_new)| !is_new),
        "the replay extends lineages"
    );

    // lineage_overview names the engine's best branch of every lineage.
    let mut by_lineage: BTreeMap<&str, Vec<(f64, u64)>> = BTreeMap::new();
    for branch in collection.published_branches() {
        by_lineage
            .entry(branch.lineage_designation.0.as_str())
            .or_default()
            .push((branch.cumulative_llr, branch.branch_id));
    }
    let expected: BTreeMap<String, (i64, f64)> = by_lineage
        .into_iter()
        .map(|(designation, branches)| {
            let best = branches[best_index(&branches, |&b| b).expect("a lineage has branches")];
            (designation.to_owned(), (best.1 as i64, ranked_llr(best.0)))
        })
        .collect();
    let overview: BTreeMap<String, (i64, f64)> = client
        .query(
            "SELECT lineage_designation, best_branch_id, cumulative_llr FROM lineage_overview",
            &[],
        )
        .expect("read lineage_overview")
        .iter()
        .map(|row| (row.get(0), (row.get(1), row.get(2))))
        .collect();
    assert_eq!(overview, expected);
}

/// What a run published, without the ids a run allocates (`branch_id`,
/// `hypothesis_id`, `lineage_id`: they depend on the run, see
/// [`common::branch_hash`]). A branch is named by its designation instead.
/// Compared row by row, so that a failure names the rows that differ.
#[derive(Debug)]
struct PublishedState {
    /// `night_summary`, without `synced_at`.
    summaries: Vec<String>,
    /// `night_lineage_updates`, lineages by designation.
    lineage_updates: Vec<String>,
    /// `lineage_status`, without `lineage_id`.
    status: Vec<String>,
    /// `lineage_overview`, the best branch by designation, without
    /// `lineage_id`.
    overview: Vec<String>,
}

/// [`night_fingerprint`] of the run's final snapshot and archive.
fn engine_fingerprint(ctx: &KalmanContext, config: &EngineConfig) -> String {
    let collection = final_collection(ctx, config);
    let last_closed = collection
        .last_closed_night_id
        .expect("the run closed nights");
    night_fingerprint(last_closed, &collection)
}

/// The [`PublishedState`] the database holds.
fn published_state(client: &mut Client) -> PublishedState {
    PublishedState {
        summaries: rows_as_text(
            client,
            "SELECT night_id, n_received, n_accepted, n_rejected_no_object, n_rejected_cut, \
             n_rejected_unconvertible, n_rejected_duplicate, n_late, n_visits, \
             n_lineages_updated, n_new_lineages, n_trashed, n_reactivated FROM night_summary",
        ),
        lineage_updates: rows_as_text(
            client,
            "SELECT night_id, lineage_designation, is_new FROM night_lineage_updates",
        ),
        status: rows_as_text(
            client,
            "SELECT lineage_designation, status, class, trashed_at_night, trash_reason, \
             reactivated, reactivated_at_night FROM lineage_status",
        ),
        overview: rows_as_text(
            client,
            "SELECT o.lineage_designation, b.designation, o.cumulative_llr, o.n_real_updates, \
             o.arc_length_days, o.n_nights, o.median_inter_night_dt_days, o.n_observations, \
             o.well_sampled_nights, o.class, o.status \
             FROM lineage_overview o JOIN branches b ON b.branch_id = o.best_branch_id",
        ),
    }
}

/// Every row `query` returns, as its text form, sorted.
fn rows_as_text(client: &mut Client, query: &str) -> Vec<String> {
    client
        .query(&format!("SELECT t::text FROM ({query}) t ORDER BY 1"), &[])
        .expect("read rows")
        .iter()
        .map(|row| row.get(0))
        .collect()
}

#[test]
fn an_interrupted_night_publishes_the_same_reports() {
    let _database = lock_database();
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = alerts(&obs_dataset);
    let mut client = connect();

    // Reference: start to finish, one alert per batch.
    reset_database(&mut client);
    let reference_config = engine_config(&storage_dir(&tmp, "reference"));
    let reference_ctx = kalman_context(&reference_config);
    let reference_seeding = seeding_context(&reference_config);
    driver(
        alerts.clone(),
        database(&database_url()),
        &reference_ctx,
        &reference_seeding,
        &reference_config,
    )
    .run()
    .expect("reference run");
    let reference = published_state(&mut client);
    let reference_engine = engine_fingerprint(&reference_ctx, &reference_config);

    // Interrupted inside a night, its last batches journaled but not
    // acknowledged: no night opened or closed during them, so their entries
    // are all in the journal.
    reset_database(&mut client);
    let config = engine_config(&storage_dir(&tmp, "interrupted"));
    let ctx = kalman_context(&config);
    let seeding = seeding_context(&config);
    let mut first = driver(
        alerts.clone(),
        database(&database_url()),
        &ctx,
        &seeding,
        &config,
    );
    let mut states = Vec::new();
    let mut n_steps = 0;
    loop {
        assert!(
            first.step().expect("step"),
            "stopped before the stream ended"
        );
        n_steps += 1;
        let stats = first.stats();
        states.push((stats.n_nights_closed, first.open_night_id()));
        let settled = states.len() > N_UNACKNOWLEDGED
            && states[states.len() - 1 - N_UNACKNOWLEDGED..]
                .windows(2)
                .all(|pair| pair[0] == pair[1]);
        if stats.n_nights_closed >= 2
            && first.open_night_id().is_some()
            && settled
            && stats.n_accepted % 3 == 1
        {
            break;
        }
    }
    drop(first);

    // The source resumes from its last acknowledgement.
    let resumed = driver(
        alerts[n_steps - N_UNACKNOWLEDGED..].to_vec(),
        database(&database_url()),
        &ctx,
        &seeding,
        &config,
    )
    .run()
    .expect("resumed run");
    assert_eq!(
        resumed.n_redelivered, N_UNACKNOWLEDGED,
        "the unacknowledged alerts are recognised"
    );

    assert_eq!(
        engine_fingerprint(&ctx, &config),
        reference_engine,
        "engine state"
    );
    let resumed_state = published_state(&mut client);
    assert_eq!(
        resumed_state.summaries, reference.summaries,
        "night_summary"
    );
    assert_eq!(
        resumed_state.lineage_updates, reference.lineage_updates,
        "night_lineage_updates"
    );
    assert_eq!(resumed_state.status, reference.status, "lineage_status");
    assert_eq!(
        resumed_state.overview, reference.overview,
        "lineage_overview"
    );
}

#[test]
fn a_night_already_written_is_kept() {
    let _database = lock_database();
    let mut client = connect();
    reset_database(&mut client);
    schema::migrate(&mut client).expect("migrate");

    let report = |n_received: u64| NightReport {
        night_id: Some(60_500),
        step: 0,
        n_visits: 1,
        lineages: vec![LineageNightUpdate {
            lineage_id: 1,
            lineage_designation: BranchId("L1".into()),
            is_new: true,
        }],
        n_trashed: 0,
        n_reactivated: 0,
        alerts: AlertCounts {
            n_received,
            n_accepted: n_received,
            ..AlertCounts::default()
        },
    };
    write_night_rows(&mut client, &NightRows::of(&[report(4)])).expect("first write");
    let written = night_digests(&mut client);
    write_night_rows(&mut client, &NightRows::of(&[report(9)])).expect("second write");
    assert_eq!(night_digests(&mut client), written);
    let n_received: i64 = client
        .query_one("SELECT n_received FROM night_summary", &[])
        .expect("read")
        .get(0);
    assert_eq!(n_received, 4);
}
