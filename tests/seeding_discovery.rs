//! End-to-end test of the seeding: three nights of a synthetic Keplerian
//! object, seen by Rubin (X05), become one orbit and one new lineage on the
//! night that completes the chain, and not before. The lineage's filter is
//! then checked against the one-hypothesis Kalman bank it replaced, on a
//! later night of the same object.
//!
//! The detections are exact astrometric positions (light time included) of
//! a main-belt object near opposition, three per night, 20 minutes apart.
//! The observer states come from the same JPL ephemeris and UT1 table as
//! the engine's (`tests/config.yaml`'s `kalman_shared_context`), so the
//! only error left is the model's.

use fink_fat_engine::{
    engine_config::{EngineConfig, kalman_context::KalmanContext},
    seeding::{SeedingContext, SeedingState, intra_night::LinkCost},
    topocentric_kf::{
        branching::BranchCollection,
        kalman_bank::{
            KFBank, KFBankSnapshot, ellipse_region_finder::top_k::TopK,
            hypothesis::HypothesisSnapshot,
        },
        lineage_filter::LineageFilter,
    },
};
use fink_fat_orbit::{ObserverGeometry, to_keplerian};
use nalgebra::{Rotation3, Vector3};
use outfit::{
    GAUSS_GRAV, VLIGHT_AU,
    constants::ROT_EQUMJ2000_TO_ECLMJ2000,
    kepler::{SolverType, propagate_universal},
};
use photom::{
    NightId,
    coordinates::equatorial::EquCoord,
    observation_dataset::{
        ObsDataset,
        observation::{Observation, ObservationInput},
    },
    observer::{dataset::ObserverId, error_model::ObsErrorModel},
    photometry::{Filter, Photometry},
};

/// The three nights (MJD of their `dayObs`) and the delay between them.
const NIGHTS: [u32; 3] = [61_000, 61_001, 61_003];
/// A night after the chain, on which the lineage is extended.
const LATER_NIGHT: u32 = 61_005;
/// Fraction of the day of the first detection of each night.
const FIRST_DETECTION: f64 = 0.10;
/// Time between two detections of a night: 20 minutes.
const CADENCE: f64 = 20.0 / 1440.0;
/// Detections per night.
const PER_NIGHT: u64 = 3;
/// Semi-major axis of the object's circular orbit, au.
const SEMI_MAJOR_AXIS: f64 = 2.5;
/// Inclination of the object's orbit on the ecliptic, rad.
const INCLINATION: f64 = 0.1;
/// Obliquity of the ecliptic at J2000, rad.
const OBLIQUITY: f64 = 0.409_092_804_222_329;
/// Reported astrometric uncertainty of every detection: 0.1″.
const ASTROMETRIC_ERROR: f64 = 0.1 / 206_264.806_247_096_36;

/// The engine configuration of the test: `tests/config.yaml`'s, Rubin's
/// field of view and error model, and no link prior (ranking by the gates).
fn config() -> EngineConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/config.yaml");
    let mut config = fink_fat_io::config::load_engine_config(camino::Utf8Path::new(path))
        .expect("load engine config");
    let seeding = &mut config.seeding;
    seeding.intra_night.field_of_view_deg2 = 9.6;
    seeding.intra_night.first_pass.cost = LinkCost::Gates;
    if let Some(second) = seeding.intra_night.second_pass.as_mut() {
        second.cost = LinkCost::Gates;
        second.keep_min_llr = None;
    }
    seeding.iod.error_model = ObsErrorModel::LSST;
    config
}

/// Epochs (MJD TT) of the detections of the night of `day_obs` (MJD).
fn epochs(day_obs: u32) -> impl Iterator<Item = f64> {
    let start = f64::from(day_obs) + FIRST_DETECTION;
    (0..PER_NIGHT).map(move |i| start + i as f64 * CADENCE)
}

/// A detection of Rubin at `mjd_tt`, at `(ra, dec)`.
fn detection(id: u64, ra: f64, dec: f64, mjd_tt: f64) -> ObservationInput {
    ObservationInput::new(
        id,
        EquCoord::new(ra, ASTROMETRIC_ERROR, dec, ASTROMETRIC_ERROR),
        Photometry {
            magnitude: 20.0,
            error: 0.05,
            filter: Filter::Int(1),
        },
        mjd_tt,
        Some(ObserverId::MpcCode(*b"X05")),
    )
}

/// A dataset of `inputs`, Rubin's error model resolving its observatory.
fn dataset(inputs: Vec<ObservationInput>) -> ObsDataset {
    ObsDataset::empty()
        .with_error_model(ObsErrorModel::LSST)
        .push_observation(inputs)
        .expect("unique ids")
        .0
}

/// The detections of the object over `nights` (MJD of their `dayObs`, in
/// increasing order), numbered in time order from 0: one dataset holding
/// them all.
///
/// The object is on a circular orbit of [`SEMI_MAJOR_AXIS`], at opposition
/// at the first epoch, its plane inclined by [`INCLINATION`] on the
/// ecliptic. Each position is the object's at the emission epoch, seen from
/// the observer's heliocentric position at the detection epoch.
fn detections(ctx: &KalmanContext, nights: &[u32]) -> ObsDataset {
    let epochs: Vec<f64> = nights.iter().copied().flat_map(epochs).collect();

    // Observer states at every epoch, through the engine's own geometry.
    let placeholders = dataset(
        epochs
            .iter()
            .enumerate()
            .map(|(id, &t)| detection(id as u64, 0.0, 0.0, t))
            .collect(),
    );
    let placeholders: Vec<&Observation> = placeholders.iter_observations().collect();
    let ephem = ctx.get_ephem();
    let mut geometry = ObserverGeometry::new();
    geometry
        .insert(&placeholders, &ephem.jpl, &ephem.ut1_provider)
        .expect("observer states");
    let observer: Vec<Vector3<f64>> = placeholders
        .iter()
        .map(|o| geometry.state(o).expect("inserted").position)
        .collect();

    // The object at the first epoch, ecliptic then equatorial J2000.
    let to_equatorial = Rotation3::from_axis_angle(&Vector3::x_axis(), OBLIQUITY);
    let earth = to_equatorial.inverse() * observer[0];
    let radial = Vector3::new(earth.x, earth.y, 0.0).normalize();
    let along =
        Rotation3::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2) * radial;
    let tilt = Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(radial), INCLINATION);
    let speed = GAUSS_GRAV * SEMI_MAJOR_AXIS.powf(-0.5);
    let t0 = epochs[0];
    let r0 = to_equatorial * (radial * SEMI_MAJOR_AXIS);
    let v0 = to_equatorial * (tilt * along * speed);
    let position_at = |t: f64| {
        propagate_universal(&r0, &v0, t0, t, SolverType::default())
            .expect("propagate")
            .r1
    };

    let inputs = epochs
        .iter()
        .zip(&observer)
        .enumerate()
        .map(|(id, (&t, observer))| {
            let mut topocentric = position_at(t) - observer;
            for _ in 0..3 {
                topocentric = position_at(t - topocentric.norm() / VLIGHT_AU) - observer;
            }
            let ra = topocentric
                .y
                .atan2(topocentric.x)
                .rem_euclid(std::f64::consts::TAU);
            let dec = (topocentric.z / topocentric.norm()).asin();
            detection(id as u64, ra, dec, t)
        })
        .collect();
    dataset(inputs)
}

/// The detections of `dataset` on the night of `day_obs` (MJD).
fn night_detections(dataset: &ObsDataset, day_obs: u32) -> Vec<&Observation> {
    let start = f64::from(day_obs);
    dataset
        .iter_observations()
        .filter(|o| (start..start + 1.0).contains(&o.mjd_tt()))
        .collect()
}

#[test]
fn three_nights_of_an_object_give_its_orbit_on_the_third() {
    let config = config();
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let seeding = SeedingContext::new(config.seeding.clone(), None).expect("seeding context");
    let detections = detections(&ctx, &NIGHTS);

    let mut state = SeedingState::default();
    let mut seeds = Vec::new();
    for &night_id in &NIGHTS {
        let tonight = night_detections(&detections, night_id);
        assert_eq!(tonight.len(), PER_NIGHT as usize);
        seeds.push(
            state
                .close_night(&seeding, ctx.get_ephem(), NightId(night_id), &tonight)
                .expect("seed the night"),
        );
    }

    for (night, seeds) in seeds.iter().enumerate() {
        assert_eq!(
            seeds.report.intra_night.first_pass_tracklets, 1,
            "night {night}: {:?}",
            seeds.report
        );
    }
    assert!(seeds[0].orbits.is_empty() && seeds[1].orbits.is_empty());
    let orbits = &seeds[2].orbits;
    assert_eq!(orbits.len(), 1, "{:?}", seeds[2].report);
    let orbit = &orbits[0];
    let chain_nights: Vec<NightId> = orbit.chain.tracklets().iter().map(|t| t.night).collect();
    assert_eq!(chain_nights, NIGHTS.map(NightId));
    assert_eq!(orbit.observations.len(), NIGHTS.len() * PER_NIGHT as usize);
    assert!(orbit.normalized_rms <= 1.0, "rms {}", orbit.normalized_rms);

    let elements = to_keplerian(&orbit.orbit).expect("Keplerian elements");
    assert!(
        (elements.semi_major_axis - SEMI_MAJOR_AXIS).abs() < 0.05,
        "a = {}",
        elements.semi_major_axis
    );
    assert!(
        elements.eccentricity < 0.02,
        "e = {}",
        elements.eccentricity
    );
    assert!(
        (elements.inclination - INCLINATION).abs() < 0.01,
        "i = {}",
        elements.inclination
    );
}

/// The branches after advancing the engine over [`NIGHTS`] of `detections`.
/// Asserts that no lineage starts before the chain is complete.
fn advance_over_the_chain<'ctx>(
    config: &'ctx EngineConfig,
    ctx: &'ctx KalmanContext,
    detections: &ObsDataset,
) -> BranchCollection<'ctx, 'ctx> {
    let seeding = SeedingContext::new(config.seeding.clone(), None).expect("seeding context");
    let mut collection = BranchCollection::empty();
    for (night, &night_id) in NIGHTS.iter().enumerate() {
        let step = collection.current_step;
        collection = collection
            .advance_one_night(
                &night_detections(detections, night_id),
                detections,
                config,
                ctx,
                &seeding,
                step,
                Some(NightId(night_id)),
            )
            .expect("advance the night");
        if night < NIGHTS.len() - 1 {
            assert!(
                collection.branches.is_empty(),
                "night {night}: a lineage before the chain is complete"
            );
        }
    }
    collection
}

#[test]
fn three_nights_of_an_object_start_one_lineage_on_the_third() {
    let config = config();
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let detections = detections(&ctx, &NIGHTS);

    let collection = advance_over_the_chain(&config, &ctx, &detections);

    assert_eq!(collection.branches.len(), 1);
    let branch = &collection.branches[0];
    let mut track: Vec<u64> = branch.track_ids().to_vec();
    track.sort_unstable();
    let every: Vec<u64> = (0..NIGHTS.len() as u64 * PER_NIGHT).collect();
    assert_eq!(track, every);
}

/// Whether `a` and `b` agree to a relative `1e-12`.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

/// The one-hypothesis Kalman bank of the tracking before the lineage
/// filter: `filter`'s state, history and magnitude estimate.
fn one_hypothesis_bank<'s, 'c>(
    filter: &LineageFilter<'s, 'c>,
    ctx: &'s KalmanContext,
) -> KFBank<'s, 'c> {
    KFBank::from_snapshot(
        KFBankSnapshot {
            hypotheses: vec![HypothesisSnapshot {
                kf: filter.kf().to_snapshot(),
                log_weight: 0.0,
                id: 0,
                recent_log_liks: Vec::new(),
            }],
            n_steps: filter.track_ids().len() - 1,
            track_ids: filter.track_ids().to_vec(),
            absolute_magnitude_estimate: filter.absolute_magnitude_estimate(),
            absolute_magnitude_sample_count: filter.absolute_magnitude_sample_count(),
        },
        ctx,
        filter.config(),
    )
}

#[test]
fn the_lineage_filter_extends_the_lineage_as_a_one_hypothesis_bank() {
    let config = config();
    let ctx = fink_fat_io::ephem::build_kalman_context(&config.kalman_shared_context)
        .expect("load the ephemeris");
    let mut nights = NIGHTS.to_vec();
    nights.push(LATER_NIGHT);
    let detections = detections(&ctx, &nights);
    let collection = advance_over_the_chain(&config, &ctx, &detections);
    assert_eq!(collection.branches.len(), 1);
    let filter = &collection.branches[0].filter;
    let bank = one_hypothesis_bank(filter, &ctx);

    // The first detection of the later night, and its observer.
    let obs = night_detections(&detections, LATER_NIGHT)[0];
    let ephem = ctx.get_ephem();
    let mut geometry = ObserverGeometry::new();
    geometry
        .insert(&[obs], &ephem.jpl, &ephem.ut1_provider)
        .expect("observer state");
    let observer = geometry.state(obs).expect("inserted");
    // The Kalman filter's frame, as `filter_from_orbit` and the night loop
    // (`KalmanContext::helio_observer_state`) give it.
    let r_obs = ROT_EQUMJ2000_TO_ECLMJ2000 * observer.position;
    let v_obs = ROT_EQUMJ2000_TO_ECLMJ2000 * observer.velocity;

    // The prediction: the same Gaussian.
    let predicted = filter
        .predict_to(obs.mjd_tt(), r_obs, v_obs)
        .expect("predict the filter");
    let predicted_bank = bank.predict_to(obs.mjd_tt(), r_obs, v_obs);
    assert_eq!(predicted_bank.len(), 1);
    let bank_kf = &predicted_bank.hypotheses()[0].kf;
    assert_eq!(predicted.kf().state, bank_kf.state);
    assert_eq!(predicted.kf().covariance, bank_kf.covariance);

    // The search region: the bank's, over its single hypothesis.
    let params = &config.advance_params;
    let region = predicted
        .search_region(params.obs_noise.into(), params.radius_strategy)
        .expect("filter search region");
    let bank_region = predicted_bank
        .search_region(params.obs_noise.into(), TopK::All, params.radius_strategy)
        .expect("bank search region");
    assert_eq!(region.components.len(), 1);
    assert_eq!(bank_region.components.len(), 1);
    assert!(close(region.center_ra, bank_region.center_ra));
    assert!(close(region.center_dec, bank_region.center_dec));
    assert!(close(region.radius_rad, bank_region.radius_rad));
    assert_eq!(region.components[0].s, bank_region.components[0].s);

    // The extension: the likelihood of the one-component mixture, the same
    // update and the same history.
    let (extended, likelihood) = predicted.branch_with(obs).expect("in the gate");
    let (extended_bank, bank_likelihood) = predicted_bank.branch_with(obs).expect("in the gate");
    assert!(likelihood > 0.0);
    assert!(
        close(likelihood, bank_likelihood),
        "{likelihood} vs {bank_likelihood}"
    );
    let bank_kf = &extended_bank.hypotheses()[0].kf;
    assert_eq!(extended.kf().state, bank_kf.state);
    assert_eq!(extended.kf().covariance, bank_kf.covariance);
    assert_eq!(extended.track_ids(), extended_bank.track_ids());
    assert_eq!(
        extended.absolute_magnitude_estimate(),
        extended_bank.absolute_magnitude_estimate()
    );
    assert_eq!(
        extended.absolute_magnitude_sample_count(),
        extended_bank.absolute_magnitude_sample_count()
    );

    // The snapshot gives the same filter back.
    let back = LineageFilter::from_snapshot(extended.to_snapshot(), &ctx, filter.config());
    assert_eq!(back.kf().state, extended.kf().state);
    assert_eq!(back.kf().covariance, extended.kf().covariance);
    assert_eq!(back.kf().epoch, extended.kf().epoch);
    assert_eq!(back.track_ids(), extended.track_ids());
    assert_eq!(
        back.absolute_magnitude_estimate(),
        extended.absolute_magnitude_estimate()
    );
    assert_eq!(
        back.absolute_magnitude_sample_count(),
        extended.absolute_magnitude_sample_count()
    );
}
