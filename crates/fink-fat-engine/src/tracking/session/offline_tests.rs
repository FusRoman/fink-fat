//! End-to-end runs of a [`NightSession`] offline: synthetic objects seen
//! from an Earth-like observer, through a [`VisitEphemeris`] that needs no
//! ephemeris file. No seeding (the night has no identifier) and no close
//! (it needs the JPL ephemeris): the visits of three nights are folded into
//! one session.

use std::collections::{BTreeMap, HashSet};

use nalgebra::{Rotation3, Vector3};
use photom::observation_dataset::{ObsId, observation::Observation};

use super::{NightSession, VisitOutcome};
use crate::{
    engine_config::{
        lineage_filter_config::LineageFilterConfig, night_advance_params::NightAdvanceParams,
    },
    kalman::{
        CartesianState, KalmanConfig, KalmanFilter, Observer,
        test_support::{
            ARCSEC, Gaussian, T0, circular_object, filter_on, moderate_covariance, observer_at,
            true_sky_position,
        },
    },
    sky_index::healpix_binner::HealpixBinner,
    tracking::{
        Branch, BranchCollection, FilterModel, LineageFilter, VisitEphemeris, VisitSettings,
        test_support::{DETECTION_SIGMA, detections, root_branch},
        visit::Visit,
    },
};

/// Objects tracked, one lineage each.
const N_OBJECTS: usize = 4;
/// Id of the detection each lineage starts from (not in the visits).
const ROOT_DETECTION: ObsId = 900_000;
/// HEALPix depth of the visits' alert index, the production one.
const DEPTH: u8 = 8;

/// Object `k`: a circular orbit, `2.5k°` of heliocentric longitude from
/// opposition at `T0`, a few degrees apart on the sky from the next one.
fn object(k: usize) -> CartesianState {
    let base = circular_object(2.3 + 0.2 * k as f64, (5.0 + 3.0 * k as f64).to_radians());
    let rotation = Rotation3::from_axis_angle(&Vector3::z_axis(), (2.5 * k as f64).to_radians());
    CartesianState {
        pos: rotation * base.pos,
        vel: rotation * base.vel,
    }
}

/// Object `k`'s filter at `T0`, on its true state.
fn truth(k: usize) -> KalmanFilter {
    filter_on(&object(k), moderate_covariance())
}

/// Three nights of three visits each, 30 minutes apart: the first visit of
/// a night sees objects 0 and 1, the second objects 2 and 3, the third all
/// of them. Each object seen brings its detection (0.5″ noise) and five
/// clutter alerts within ~10′.
struct Scenario {
    observations: Vec<Observation>,
    /// Per visit, its epoch and the indices of its observations.
    visits: Vec<(f64, Vec<usize>)>,
    /// Per object, the ids of its detections, in time order.
    tracks: Vec<Vec<ObsId>>,
}

fn scenario() -> Scenario {
    let config = KalmanConfig::default();
    let truths: Vec<KalmanFilter> = (0..N_OBJECTS).map(truth).collect();
    let mut noise = Gaussian::new(0x5EED);
    let mut rows = Vec::new();
    let mut visits = Vec::new();
    let mut tracks = vec![Vec::new(); N_OBJECTS];
    for night in 1..=3 {
        for (k, seen) in [&[0, 1][..], &[2, 3], &[0, 1, 2, 3]]
            .into_iter()
            .enumerate()
        {
            let epoch = T0 + f64::from(night) + 0.02 * k as f64;
            let mut members = Vec::new();
            for &object in seen {
                let (ra, dec) = true_sky_position(&truths[object], &config, epoch);
                let id = rows.len() as ObsId;
                tracks[object].push(id);
                members.push(rows.len());
                rows.push((
                    id,
                    ra + DETECTION_SIGMA * noise.sample(),
                    dec + DETECTION_SIGMA * noise.sample(),
                    epoch,
                    20.0,
                ));
                for _ in 0..5 {
                    members.push(rows.len());
                    rows.push((
                        rows.len() as ObsId,
                        ra + 600.0 * ARCSEC * noise.sample(),
                        dec + 600.0 * ARCSEC * noise.sample(),
                        epoch,
                        20.0 + noise.sample(),
                    ));
                }
            }
            visits.push((epoch, members));
        }
    }
    Scenario {
        observations: detections(&rows),
        visits,
        tracks,
    }
}

/// One lineage per object, its root on the object's true state.
fn collection() -> BranchCollection {
    let mut collection = BranchCollection::empty();
    collection.branches = (0..N_OBJECTS)
        .map(|k| {
            let filter = LineageFilter::new(truth(k), ROOT_DETECTION + k as ObsId);
            root_branch(filter, k as u64, 0)
        })
        .collect();
    collection
}

/// The synthetic observer, except at the epoch `unresolved`.
struct Synthetic {
    unresolved: Option<f64>,
}

impl VisitEphemeris for Synthetic {
    fn observer(&self, _representative: &Observation, epoch: f64) -> Option<Observer> {
        (self.unresolved != Some(epoch)).then(|| observer_at(epoch))
    }
}

const RESOLVED: Synthetic = Synthetic { unresolved: None };

/// Fold every visit of `scenario` into one session.
fn run(
    scenario: &Scenario,
    params: &NightAdvanceParams,
    ephemeris: &impl VisitEphemeris,
) -> (NightSession, Vec<VisitOutcome>) {
    let kalman = KalmanConfig::default();
    let lineage = LineageFilterConfig::default();
    let settings = VisitSettings {
        filter: FilterModel {
            kalman: &kalman,
            lineage: &lineage,
        },
        params,
    };
    let binner = HealpixBinner::new(DEPTH);
    let mut session = NightSession::begin(collection(), None, 1)
        .unwrap_or_else(|_| panic!("a night without identifier is never refused"));
    let mut outcomes = Vec::new();
    for (epoch, members) in &scenario.visits {
        let observations: Vec<&Observation> =
            members.iter().map(|&i| &scenario.observations[i]).collect();
        let visit = Visit {
            epoch: *epoch,
            representative_obs: observations[0],
            observations,
        };
        outcomes.push(session.advance_visit(&visit, ephemeris, settings, &binner));
    }
    (session, outcomes)
}

/// The best branch of each lineage (highest cumulative LLR).
fn best_branches(session: &NightSession) -> BTreeMap<u64, &Branch> {
    let mut best: BTreeMap<u64, &Branch> = BTreeMap::new();
    for branch in session.live_branches() {
        best.entry(branch.lineage_id)
            .and_modify(|current| {
                if branch.cumulative_llr > current.cumulative_llr {
                    *current = branch;
                }
            })
            .or_insert(branch);
    }
    best
}

/// What a branch is, its ids aside: branch ids come from a counter shared
/// by the lineages advanced in parallel, so they are unique but not
/// reproducible.
#[derive(Debug, PartialEq)]
struct BranchContent {
    lineage_id: u64,
    track_ids: Vec<ObsId>,
    cumulative_llr: u64,
    state: Vec<u64>,
    n_real_updates: usize,
}

fn contents(session: &NightSession) -> Vec<BranchContent> {
    session
        .live_branches()
        .map(|branch| BranchContent {
            lineage_id: branch.lineage_id,
            track_ids: branch.track_ids().to_vec(),
            cumulative_llr: branch.cumulative_llr.to_bits(),
            state: branch
                .filter
                .kf()
                .state()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
            n_real_updates: branch.n_real_updates,
        })
        .collect()
}

/// The detections of object `k` a lineage should end with, its root first.
fn expected_track(scenario: &Scenario, k: usize) -> Vec<ObsId> {
    std::iter::once(ROOT_DETECTION + k as ObsId)
        .chain(scenario.tracks[k].iter().copied())
        .collect()
}

#[test]
fn every_lineage_follows_its_object() {
    let scenario = scenario();
    let (session, outcomes) = run(&scenario, &NightAdvanceParams::default(), &RESOLVED);

    assert!(outcomes.iter().all(|outcome| outcome.observer_resolved));
    let best = best_branches(&session);
    assert_eq!(best.len(), N_OBJECTS);
    for (k, branch) in best.values().enumerate() {
        assert_eq!(
            branch.track_ids(),
            expected_track(&scenario, k),
            "lineage {k}"
        );
        assert_eq!(branch.n_real_updates, 1 + scenario.tracks[k].len());
    }
    for track in &scenario.tracks {
        assert!(
            track
                .iter()
                .all(|id| session.consumed_observation_ids.contains(id))
        );
    }
}

#[test]
fn the_run_is_deterministic() {
    let scenario = scenario();
    let params = NightAdvanceParams::default();
    let (first, first_outcomes) = run(&scenario, &params, &RESOLVED);
    let (second, second_outcomes) = run(&scenario, &params, &RESOLVED);

    assert_eq!(first_outcomes, second_outcomes);
    assert_eq!(contents(&first), contents(&second));
}

#[test]
fn the_prefilter_loses_no_association() {
    let scenario = scenario();
    let params = NightAdvanceParams::default();
    // Every lineage registered everywhere and tested at every visit within
    // 17° of it: the whole scenario.
    let exhaustive = NightAdvanceParams {
        quick_reject_radius_rad: 0.3,
        prefilter_wide_radius_rad: 0.0,
        ..NightAdvanceParams::default()
    };

    let (filtered, filtered_outcomes) = run(&scenario, &params, &RESOLVED);
    let (reference, reference_outcomes) = run(&scenario, &exhaustive, &RESOLVED);

    // The pre-filter did skip lineages...
    let gated = |outcomes: &[VisitOutcome]| -> usize {
        outcomes
            .iter()
            .map(|outcome| outcome.n_lineages_gated)
            .sum()
    };
    assert!(gated(&filtered_outcomes) < gated(&reference_outcomes));
    // ...but none that had a detection to associate.
    assert_eq!(
        filtered.consumed_observation_ids,
        reference.consumed_observation_ids
    );
    let tracks = |session: &NightSession| -> Vec<Vec<ObsId>> {
        best_branches(session)
            .values()
            .map(|branch| branch.track_ids().to_vec())
            .collect()
    };
    assert_eq!(tracks(&filtered), tracks(&reference));
}

#[test]
fn no_lineage_ever_exceeds_the_branch_cap() {
    let scenario = scenario();
    for cap in 1..=3 {
        let params = NightAdvanceParams {
            branch_cap: cap,
            ..NightAdvanceParams::default()
        };
        let (session, outcomes) = run(&scenario, &params, &RESOLVED);

        assert!(
            outcomes
                .iter()
                .all(|outcome| outcome.n_branches <= cap * N_OBJECTS)
        );
        let mut per_lineage: BTreeMap<u64, usize> = BTreeMap::new();
        for branch in session.live_branches() {
            *per_lineage.entry(branch.lineage_id).or_default() += 1;
        }
        assert_eq!(per_lineage.len(), N_OBJECTS);
        assert!(
            per_lineage.values().all(|&n| n <= cap),
            "cap {cap}: {per_lineage:?}"
        );
    }
}

#[test]
fn branch_ids_are_never_reused() {
    let scenario = scenario();
    let (session, _) = run(&scenario, &NightAdvanceParams::default(), &RESOLVED);

    let ids: Vec<u64> = session
        .live_branches()
        .map(|branch| branch.branch_id)
        .collect();
    let unique: HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len());
    // Above every id handed out before the night (the roots').
    assert!(ids.iter().all(|&id| id >= N_OBJECTS as u64));
    assert!(ids.iter().all(|&id| id < session.ids.next_branch_id));
}

#[test]
fn an_unresolved_visit_is_skipped_and_the_lineages_carry_on() {
    let scenario = scenario();
    // The first visit of the second night: objects 0 and 1.
    let (skipped_epoch, skipped_members) = &scenario.visits[3];
    let skipped: HashSet<ObsId> = skipped_members
        .iter()
        .map(|&i| *scenario.observations[i].id())
        .collect();
    let ephemeris = Synthetic {
        unresolved: Some(*skipped_epoch),
    };

    let (session, outcomes) = run(&scenario, &NightAdvanceParams::default(), &ephemeris);

    assert!(!outcomes[3].observer_resolved);
    assert_eq!(session.n_unresolved_visits(), 1);
    for (k, branch) in best_branches(&session).values().enumerate() {
        let expected: Vec<ObsId> = expected_track(&scenario, k)
            .into_iter()
            .filter(|id| !skipped.contains(id))
            .collect();
        assert_eq!(branch.track_ids(), expected, "lineage {k}");
    }
}
