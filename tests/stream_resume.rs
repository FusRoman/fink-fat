//! Crash recovery of `fink-fat-stream`'s [`Driver`].
//!
//! The `tests/data` nights are turned into synthetic Rubin alerts
//! ([`AlertRecord`]s: a `visit` per exposure epoch, fluxes from the
//! magnitudes, arrival three minutes after the exposure) and replayed twice
//! through the driver, each run with its own storage directory:
//!
//! * **reference**: start to finish;
//! * **interrupted**: stopped mid-night — the driver is dropped without
//!   closing, as a killed process would leave it, with a batch torn at the
//!   end of the archive log — then restarted from its storage with a fresh
//!   replay of the whole dump.
//!
//! Both must end on the same state: same branches (id-agnostic fingerprint,
//! see `common/`), same id counters, same last closed night, same archive.
//!
//! A damaged snapshot, on the other hand, must stop the driver.

mod common;

use common::{
    archived_hash, combine_unordered, load_fixture, night_fingerprint, seeding_context,
    stream::{archiving_engine_config, day_obs_of, engine_config, storage_dir, synthetic_alerts},
};
use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    seeding::SeedingContext,
};
use fink_fat_io::{IoError, archive, snapshot};
use fink_fat_stream::{
    AlertRecord, Driver, DriverConfig, DriverStats, ReplaySource, StreamError, StreamPaths,
};

/// Alerts per replay batch: one, so the driver can be stopped anywhere.
const BATCH_SIZE: usize = 1;
/// Nights closed before the interrupted run is stopped.
const STOP_AFTER_NIGHTS: usize = 8;

fn driver<'a>(
    alerts: &[AlertRecord],
    ctx: &'a KalmanContext,
    seeding: &'a SeedingContext,
    config: &'a EngineConfig,
) -> Driver<'a, 'a, ReplaySource> {
    let source = ReplaySource::from_records(alerts.to_vec(), BATCH_SIZE);
    Driver::new(source, DriverConfig::default(), ctx, seeding, config).expect("start driver")
}

/// Everything the two runs must agree on, read back from storage.
fn final_state(ctx: &KalmanContext, config: &EngineConfig) -> (String, String, u64) {
    let paths = StreamPaths::under(config);
    let collection = snapshot::load(&paths.snapshot, ctx, config).expect("load final snapshot");
    let last_closed = collection
        .last_closed_night_id
        .expect("the run closed nights");
    let archived = archive::read_log(&paths.archive).expect("read archive");
    (
        night_fingerprint(last_closed, &collection),
        format!("{:?}", collection.ids),
        combine_unordered(archived.iter().map(archived_hash).collect()),
    )
}

#[test]
fn an_interrupted_replay_resumes_to_the_same_state() {
    let (tmp, obs_dataset, _) = load_fixture();
    let alerts = synthetic_alerts(&obs_dataset);

    // Reference: start to finish.
    // Archiving: the archive comparison needs archived trajectories.
    let reference_config = archiving_engine_config(&storage_dir(&tmp, "reference"));
    let reference_ctx =
        fink_fat_io::ephem::build_kalman_context(&reference_config.kalman_shared_context)
            .expect("load the ephemeris");
    let reference_seeding = seeding_context(&reference_config);
    let reference: DriverStats = driver(
        &alerts,
        &reference_ctx,
        &reference_seeding,
        &reference_config,
    )
    .run()
    .expect("reference run");
    assert_eq!(reference.n_accepted, alerts.len());
    assert_eq!(
        reference.n_unresolved_visits,
        0,
        "the night datasets must resolve the {} observer",
        fink_fat_sql::Survey::Lsst.mpc_code()
    );
    assert!(reference.n_nights_closed > STOP_AFTER_NIGHTS);
    assert!(
        reference.n_archived > 0,
        "the reference run must archive trajectories, or the archive comparison is vacuous"
    );

    // Interrupted: stop mid-night, once a visit of the open night was advanced.
    let config = archiving_engine_config(&storage_dir(&tmp, "interrupted"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);
    let mut first = driver(&alerts, &ctx, &seeding, &config);
    let mut visits_at_last_close = 0;
    loop {
        assert!(
            first.step().expect("step"),
            "stopped before the stream ended"
        );
        let stats = first.stats();
        if stats.n_nights_closed < STOP_AFTER_NIGHTS {
            visits_at_last_close = stats.n_visits;
        } else if first.open_night_id().is_some() && stats.n_visits > visits_at_last_close {
            break;
        }
    }
    let stopped_at = first.open_night_id();
    drop(first);
    let paths = StreamPaths::under(&config);
    assert!(
        std::fs::metadata(&paths.journal)
            .expect("journal exists")
            .len()
            > 0,
        "the open night must be journaled"
    );
    // The kill also tore a batch being appended to the archive: a length
    // prefix announcing more bytes than were written. The restart must cut
    // it off, or it swallows every batch archived after it.
    let mut archive_bytes = std::fs::read(&paths.archive).expect("read archive");
    archive_bytes.extend(1_000_000u64.to_le_bytes());
    archive_bytes.extend([0xAB; 64]);
    std::fs::write(&paths.archive, &archive_bytes).expect("tear the archive");

    // Restart from storage, replaying the whole dump again.
    let resumed_driver = driver(&alerts, &ctx, &seeding, &config);
    assert_eq!(
        resumed_driver.open_night_id(),
        stopped_at,
        "the open night is rebuilt from the journal"
    );
    let resumed = resumed_driver.run().expect("resumed run");
    assert!(
        resumed.n_redelivered > 0,
        "alerts journaled before the crash are dropped as redelivered"
    );
    assert!(resumed.n_late > 0, "alerts of closed nights are skipped");

    assert_eq!(
        final_state(&ctx, &config),
        final_state(&reference_ctx, &reference_config)
    );
}

/// A snapshot that exists but cannot be decoded is an error naming it,
/// never a fresh start: starting empty would drop every live lineage at the
/// next night close.
#[test]
fn a_damaged_snapshot_stops_the_driver() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let config = engine_config(&storage_dir(&tmp, "damaged"));
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = seeding_context(&config);
    let paths = StreamPaths::under(&config);
    std::fs::write(&paths.snapshot, b"FFATSNAP\x01\x00\x00\x00damaged").expect("write snapshot");

    let source = ReplaySource::from_records(Vec::new(), BATCH_SIZE);
    let started = Driver::new(source, DriverConfig::default(), &ctx, &seeding, &config);

    match started {
        Err(StreamError::File(IoError::Snapshot { path, .. })) => assert_eq!(path, paths.snapshot),
        Err(other) => panic!("expected a snapshot error, got {other}"),
        Ok(_) => panic!("the driver started on a damaged snapshot"),
    }
    assert_eq!(
        std::fs::read(&paths.snapshot).expect("read snapshot"),
        b"FFATSNAP\x01\x00\x00\x00damaged",
        "the damaged snapshot is not overwritten"
    );
}

#[test]
fn day_obs_of_matches_known_dates() {
    assert_eq!(day_obs_of(51_544), 20_000_101);
    assert_eq!(day_obs_of(61_344), 20_261_031);
    assert_eq!(day_obs_of(60_369), 20_240_229);
}
