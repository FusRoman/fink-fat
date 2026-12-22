//! Scope and identifiers of the alerts `fink-fat-stream`'s [`Driver`] takes
//! in, without a database.
//!
//! The `tests/data` nights are turned into synthetic Rubin alerts (see
//! `common/stream.rs`), a fraction of which are made sources of *known*
//! asteroids (no `DiaObject`, as Rubin publishes them). The driver must:
//!
//! * reject exactly those, counted apart, and account for every received
//!   alert;
//! * journal one only as a rejection (its id and reason, for the night's
//!   statistics), never as an alert, so a restart cannot resurrect it;
//! * keep both identifiers of the accepted ones in the journal;
//! * refuse to start over a journal of the previous format that still holds
//!   entries, rather than silently drop an acknowledged night.

mod common;

use common::{
    load_fixture, seeding_context,
    stream::{engine_config, storage_dir, synthetic_alerts},
};
use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    seeding::SeedingContext,
};
use fink_fat_stream::{
    AlertRecord, Driver, DriverConfig, DriverStats, NightJournal, ReplaySource, StreamError,
    StreamPaths,
    journal::{JournalEntry, LEGACY_JOURNAL_FILENAMES, RejectReason},
};

/// Alerts per replay batch: one, so the driver can be stopped anywhere.
const BATCH_SIZE: usize = 1;
/// Every `KNOWN_OBJECT_EVERY`-th alert is made a source of a known asteroid.
const KNOWN_OBJECT_EVERY: usize = 4;

fn driver<'a>(
    alerts: &[AlertRecord],
    ctx: &'a KalmanContext,
    seeding: &'a SeedingContext,
    config: &'a EngineConfig,
) -> Result<Driver<'a, 'a, ReplaySource>, StreamError> {
    let source = ReplaySource::from_records(alerts.to_vec(), BATCH_SIZE);
    Driver::new(source, DriverConfig::default(), ctx, seeding, config)
}

/// The fixture's alerts, every [`KNOWN_OBJECT_EVERY`]-th one without a
/// `DiaObject`; and the number of those.
fn mixed_alerts(alerts: &[AlertRecord]) -> (Vec<AlertRecord>, usize) {
    let mixed: Vec<AlertRecord> = alerts
        .iter()
        .enumerate()
        .map(|(i, alert)| AlertRecord {
            dia_object_id: if i % KNOWN_OBJECT_EVERY == 0 {
                None
            } else {
                alert.dia_object_id
            },
            ..alert.clone()
        })
        .collect();
    let n_known = mixed.iter().filter(|a| a.dia_object_id.is_none()).count();
    (mixed, n_known)
}

/// Every received alert ends in exactly one outcome.
fn assert_every_alert_accounted_for(stats: &DriverStats) {
    assert_eq!(
        stats.n_received,
        stats.n_accepted
            + stats.n_no_dia_object
            + stats.n_cut
            + stats.n_unconvertible
            + stats.n_duplicates
            + stats.n_late
            + stats.n_redelivered,
        "{stats:?}"
    );
}

#[test]
fn alerts_without_dia_object_are_rejected_and_counted_apart() {
    let (tmp, obs_dataset, _) = load_fixture();
    let (alerts, n_known) = mixed_alerts(&synthetic_alerts(&obs_dataset));
    assert!(n_known > 0 && n_known < alerts.len());
    let config = engine_config(&storage_dir(&tmp, "mixed"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);

    let stats = driver(&alerts, &ctx, &seeding, &config)
        .expect("start driver")
        .run()
        .expect("replay");

    assert_eq!(stats.n_received, alerts.len());
    assert_eq!(stats.n_no_dia_object, n_known);
    assert_eq!(stats.n_accepted, alerts.len() - n_known);
    assert_eq!(stats.n_cut + stats.n_unconvertible + stats.n_duplicates, 0);
    assert_every_alert_accounted_for(&stats);
    assert!(stats.n_nights_closed > 0, "the in-scope alerts are tracked");
}

#[test]
fn a_stream_of_known_objects_only_tracks_nothing() {
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts: Vec<AlertRecord> = synthetic_alerts(&obs_dataset)
        .into_iter()
        .map(|alert| AlertRecord {
            dia_object_id: None,
            ..alert
        })
        .collect();
    let config = engine_config(&storage_dir(&tmp, "known_only"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);

    let stats = driver(&alerts, &ctx, &seeding, &config)
        .expect("start driver")
        .run()
        .expect("replay");

    assert_eq!(stats.n_no_dia_object, alerts.len());
    assert_eq!((stats.n_accepted, stats.n_visits), (0, 0));
    assert_every_alert_accounted_for(&stats);
    // No night ever opened: the journal keeps the rejections, to count
    // them in the next night's statistics, and nothing to track.
    let (_, entries) =
        NightJournal::open(&StreamPaths::under(&config).journal).expect("read journal");
    assert_eq!(entries.len(), alerts.len());
    assert!(
        entries.iter().all(|entry| matches!(
            entry,
            JournalEntry::Rejected {
                reason: RejectReason::NoDiaObject,
                ..
            }
        )),
        "only rejections are journaled"
    );
}

/// Stopped mid-night, the journal holds only in-scope alerts, each with the
/// `diaObjectId` it arrived with — the replay after a restart re-ingests
/// exactly those.
#[test]
fn the_journal_holds_only_in_scope_alerts_with_their_dia_object_id() {
    let (tmp, obs_dataset, _) = load_fixture();
    let (alerts, _) = mixed_alerts(&synthetic_alerts(&obs_dataset));
    let config = engine_config(&storage_dir(&tmp, "journal"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);

    let mut running = driver(&alerts, &ctx, &seeding, &config).expect("start driver");
    while running.open_night_id().is_none() || running.stats().n_visits == 0 {
        assert!(
            running.step().expect("step"),
            "stopped before the stream ended"
        );
    }
    // Let the open night journal a few more alerts, then crash.
    for _ in 0..3 * KNOWN_OBJECT_EVERY {
        running.step().expect("step");
    }
    let stopped_at = running.open_night_id();
    drop(running);

    let journal = StreamPaths::under(&config).journal;
    let (_, entries) = NightJournal::open(&journal).expect("read journal");
    let journaled: Vec<&AlertRecord> = entries
        .iter()
        .filter_map(|entry| match entry {
            JournalEntry::Alert(record) => Some(record),
            JournalEntry::Rejected { .. } | JournalEntry::VisitEmitted { .. } => None,
        })
        .collect();
    assert!(!journaled.is_empty(), "the open night is journaled");
    for record in &journaled {
        let original = alerts
            .iter()
            .find(|a| a.dia_source_id == record.dia_source_id)
            .expect("a journaled alert comes from the stream");
        assert!(record.dia_object_id.is_some(), "{record:?}");
        assert_eq!(record.dia_object_id, original.dia_object_id);
    }

    // The restart rebuilds the same open night from it.
    let resumed = driver(&alerts, &ctx, &seeding, &config).expect("restart");
    assert_eq!(resumed.open_night_id(), stopped_at);
}

#[test]
fn a_non_empty_journal_of_the_previous_format_stops_the_start() {
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);
    let config = engine_config(&storage_dir(&tmp, "legacy"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);
    let journal = StreamPaths::under(&config).journal;
    let legacy = journal
        .parent()
        .expect("journal under storage")
        .join(LEGACY_JOURNAL_FILENAMES[0]);

    std::fs::write(&legacy, b"an acknowledged night").expect("write legacy journal");
    assert!(matches!(
        driver(&alerts, &ctx, &seeding, &config),
        Err(StreamError::LegacyLog { .. })
    ));
    assert!(legacy.exists(), "never deleted while it holds entries");

    std::fs::write(&legacy, b"").expect("empty legacy journal");
    driver(&alerts, &ctx, &seeding, &config).expect("an empty legacy journal does not block");
    assert!(!legacy.exists(), "an empty legacy journal is removed");
}
