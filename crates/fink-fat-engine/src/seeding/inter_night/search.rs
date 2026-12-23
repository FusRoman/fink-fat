//! The search of one seed against the night being closed.
//!
//! For each band of a pass, in three stages:
//!
//! 1. **Selection**: the candidates whose first detection may be in the
//!    band's image at the night's reference epoch, by the disk
//!    ([`crate::seeding::inter_night::disk`]) or the tube
//!    ([`crate::seeding::inter_night::tube`]).
//! 2. **Corridor**: the band's closest approach to the candidate's first
//!    detection ([`crate::seeding::inter_night::corridor`]), gated by
//!    `miss_max`.
//! 3. **Fit**: the χ of the best two-body orbit through the four ends
//!    ([`crate::seeding::inter_night::fit`]), gated by `chi_max`.
//!
//! A candidate keeps the band where its fit is best; it is linked if that
//! fit passes.

use std::collections::BTreeMap;

use fink_fat_orbit::ObserverState;
use photom::NightId;

use crate::seeding::{
    inter_night::{
        config::{DistanceBand, InterNightConfig},
        corridor::{closest_approach, scan},
        disk::Disk,
        fit::{FitProblem, fit_chi},
        link::{InterNightStats, Link, PassStats},
        night_index::NightIndex,
        seed_model::SeedModel,
        tube::{self, motion_margin},
    },
    sky::{ARCSEC, Tangent},
    store::{InterNightPass, LinkState},
    tracklet::Tracklet,
};

/// Margin of the tube over the corridor's gate (rad): the Lagrange model's
/// error, at most a few arcseconds over fifteen nights.
const TUBE_GATE_MARGIN: f64 = 30.0 * ARCSEC;
/// Smallest position noise of the candidates' ends assumed by the tube
/// (rad): it moves each candidate by its own measured rate.
const TUBE_MIN_NOISE: f64 = 0.3 * ARCSEC;

/// The night being closed, as every seed's search sees it.
pub(crate) struct Target<'a> {
    /// The night.
    pub night: NightId,
    /// Its tracklets, in rank order.
    pub tracklets: &'a [Tracklet],
    /// Their index.
    pub index: &'a NightIndex,
    /// Observer states at each tracklet's first and last detections.
    pub ends: Vec<(ObserverState, ObserverState)>,
    /// Observer state at the index's reference epoch.
    pub observer_ref: ObserverState,
}

/// A seed of the window, ready to search.
pub(crate) struct Seed<'a> {
    /// The tracklet.
    pub tracklet: &'a Tracklet,
    /// Its link state before this night.
    pub state: &'a LinkState,
    /// Observer states at its first and last detections.
    pub ends: (ObserverState, ObserverState),
}

/// The links of one seed to `target`, with the counts of the search.
///
/// # Arguments
///
/// - `seed` — the seed.
/// - `target` — the night being closed.
/// - `config` — the validated configuration.
/// - `min_span` — shortest span of a tracklet, days (the tube's rate noise).
pub(crate) fn search_seed(
    seed: &Seed<'_>,
    target: &Target<'_>,
    config: &InterNightConfig,
    min_span: f64,
) -> (Vec<Link>, InterNightStats) {
    let mut stats = InterNightStats {
        seeds: 1,
        ..InterNightStats::default()
    };
    let delay = target.night.0 - seed.tracklet.id.night.0;
    let model = SeedModel::new(seed.tracklet, seed.ends.1, config.bound_sigma);
    let search = PassSearch {
        seed,
        target,
        config,
        min_span,
        model: &model,
        delay,
    };
    let first = &config.first_pass;
    let mut links = search.run(InterNightPass::First, &first.bands, first.tube, &mut stats);
    // The second pass is causal: only the seeds without a first-pass link,
    // on an earlier night or on this one.
    let Some(second) = &config.second_pass else {
        return (links, stats);
    };
    if seed.state.first_pass_link.is_some() || !links.is_empty() {
        return (links, stats);
    }
    if !second.bands.iter().any(|b| delay <= b.max_delay) {
        return (links, stats);
    }
    if delay > second.short_delay
        && let Some(rho_max_below) = second.rho_max_below
        && model.rho_max() >= rho_max_below
    {
        stats.second_pass_far_seeds += 1;
        return (links, stats);
    }
    links.extend(search.run(
        InterNightPass::Second,
        &second.bands,
        second.tube,
        &mut stats,
    ));
    (links, stats)
}

/// One seed against one night: what every pass shares.
struct PassSearch<'a> {
    seed: &'a Seed<'a>,
    target: &'a Target<'a>,
    config: &'a InterNightConfig,
    min_span: f64,
    model: &'a SeedModel,
    delay: u32,
}

/// The best band of a candidate so far: `(band, miss, χ)`.
type BestBand = (usize, f64, f64);

impl PassSearch<'_> {
    /// The links of one pass, sorted by candidate.
    fn run(
        &self,
        pass: InterNightPass,
        bands: &[DistanceBand],
        tube: bool,
        stats: &mut InterNightStats,
    ) -> Vec<Link> {
        let mut pass_stats = PassStats::default();
        let mut best: BTreeMap<u32, BestBand> = BTreeMap::new();
        let mut searched = false;
        for (b, band) in bands.iter().enumerate() {
            if self.delay > band.max_delay {
                continue;
            }
            searched = true;
            self.run_band(b, band, tube, &mut best, &mut pass_stats, stats);
        }
        pass_stats.seeds = u64::from(searched);
        let links: Vec<Link> = best
            .into_iter()
            .filter(|(_, (_, _, chi))| *chi <= self.config.chi_max)
            .map(|(k, (band, miss, chi))| Link {
                seed: self.seed.tracklet.id,
                candidate: self.target.tracklets[k as usize].id,
                pass,
                band,
                miss,
                chi,
            })
            .collect();
        pass_stats.links = links.len() as u64;
        match pass {
            InterNightPass::First => stats.first_pass += pass_stats,
            InterNightPass::Second => stats.second_pass += pass_stats,
        }
        links
    }

    /// One band: every candidate selected, through the corridor and the fit,
    /// into `best`.
    fn run_band(
        &self,
        b: usize,
        band: &DistanceBand,
        tube: bool,
        best: &mut BTreeMap<u32, BestBand>,
        pass_stats: &mut PassStats,
        stats: &mut InterNightStats,
    ) {
        let (model, seed, target, config) = (self.model, self.seed, self.target, self.config);
        let nodes = model.band_nodes(band.rho_min, band.rho_max);
        if nodes.is_empty() {
            return;
        }
        pass_stats.seed_bands += 1;
        let index = target.index;
        let t_ref = index.t_ref();
        let tube_candidates = if tube {
            let radius = config.miss_max
                + TUBE_GATE_MARGIN
                + motion_margin(
                    band.rho_min,
                    index.max_dt(),
                    config.disk_noise.max(TUBE_MIN_NOISE),
                    self.min_span,
                );
            let (kept, outcome) = tube::query(
                model,
                band.range(),
                t_ref,
                &target.observer_ref,
                radius,
                index.cells(),
            );
            stats.tube.queries += 1;
            stats.tube.retries += outcome.retries;
            match kept {
                Some(_) => stats.tube.leaves += outcome.leaves,
                None => stats.tube.disk_fallbacks += 1,
            }
            kept
        } else {
            None
        };
        let candidates = tube_candidates.unwrap_or_else(|| {
            let kinematics = &seed.tracklet.kinematics;
            Disk::of_band(
                model,
                &nodes,
                t_ref,
                &target.observer_ref,
                config.disk_margin,
                config.disk_noise,
                kinematics.span(),
            )
            .candidates(index, target.tracklets, kinematics.rate())
        });
        let scan = scan(model, band.range());
        for k in candidates {
            pass_stats.candidates += 1;
            let candidate = &target.tracklets[k as usize];
            let ends = target.ends[k as usize];
            let first = &candidate.kinematics.first;
            let miss = closest_approach(
                model,
                &scan,
                first.epoch,
                &ends.0,
                &Tangent::new(first.ra, first.dec),
            );
            if miss > config.miss_max || miss.is_nan() {
                continue;
            }
            pass_stats.corridor += 1;
            let problem = FitProblem::new(
                seed.tracklet,
                seed.ends.0,
                candidate,
                ends,
                config.model_sigma,
            );
            let outcome = fit_chi(model, &scan, &problem, config.chi_max);
            pass_stats.fits += outcome.fits;
            pass_stats.fit_iterations += outcome.iterations;
            // Strictly better only: on a tie, the earlier band stays.
            if best.get(&k).is_none_or(|old| outcome.chi < old.2) {
                best.insert(k, (b, miss, outcome.chi));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;
    use outfit::kepler::{SolverType, propagate_universal};
    use photom::observation_dataset::observation::Observation;
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::{
        inter_night::seed_model::GM_SUN,
        sky::radec,
        tracklet::{IntraNightPass, TrackletId, test_support::dataset},
    };

    /// Mean motion of the observer, rad/day.
    const N_OBS: f64 = 0.017_202_098_95;
    /// Epoch of the seed's first detection.
    const T0: f64 = 61_000.3;
    /// Span of every tracklet: 30 minutes.
    const SPAN: f64 = 30.0 / 1440.0;

    /// The observer on a circular orbit at 1 au.
    fn observer(t: f64) -> ObserverState {
        let (s, c) = (N_OBS * (t - T0)).sin_cos();
        ObserverState {
            position: Vector3::new(c, s, 0.0),
            velocity: Vector3::new(-s, c, 0.0) * N_OBS,
        }
    }

    /// An object on a circular orbit of radius `a` (au), inclined by `inc`,
    /// at the angle `phase` from the observer at `T0`: its state at `T0`.
    fn object(a: f64, inc: f64, phase: f64) -> (Vector3<f64>, Vector3<f64>) {
        let (s, c) = phase.sin_cos();
        let (si, ci) = inc.sin_cos();
        let r = Vector3::new(c, s * ci, s * si) * a;
        let v = Vector3::new(-s, c * ci, c * si) * (GM_SUN / a).sqrt();
        (r, v)
    }

    /// `(ra, dec)` of the object at `t`, from its state at `T0`, shifted by
    /// `d_dec` rad.
    fn sky(state: &(Vector3<f64>, Vector3<f64>), t: f64, d_dec: f64) -> (f64, f64) {
        let p = propagate_universal(&state.0, &state.1, T0, t, SolverType::default())
            .unwrap()
            .r1;
        let (ra, dec) = radec(&(p - observer(t).position));
        (ra, dec + d_dec)
    }

    /// A tracklet of two detections at `t` and `t + SPAN`; `reverse` moves
    /// the second one backwards.
    fn tracklet(
        id: TrackletId,
        state: &(Vector3<f64>, Vector3<f64>),
        t: f64,
        d_dec: f64,
        reverse: bool,
    ) -> Tracklet {
        let (ra1, dec1) = sky(state, t, d_dec);
        let (mut ra2, mut dec2) = sky(state, t + SPAN, d_dec);
        if reverse {
            (ra2, dec2) = (2.0 * ra1 - ra2, 2.0 * dec1 - dec2);
        }
        let base = 2 * (u64::from(id.night.0) * 100 + u64::from(id.index));
        let ds = dataset(&[
            (base, ra1, dec1, t, 20.0),
            (base + 1, ra2, dec2, t + SPAN, 20.0),
        ]);
        let detections: Vec<Observation> = ds.iter_observations().cloned().collect();
        Tracklet::new(id, detections, IntraNightPass::First, None).unwrap()
    }

    fn ends(t: &Tracklet) -> (ObserverState, ObserverState) {
        (
            observer(t.kinematics.first.epoch),
            observer(t.kinematics.last.epoch),
        )
    }

    /// The links of the seed of the object, at `delay` nights, among the
    /// tracklets of the object, of the object 2° north, and of the object
    /// moving backwards.
    fn links_of(a: f64, inc: f64, phase: f64, delay: u32) -> Vec<Link> {
        let state = object(a, inc, phase);
        let seed_id = TrackletId {
            night: NightId(61_000),
            index: 0,
        };
        let seed = tracklet(seed_id, &state, T0, 0.0, false);
        let night = NightId(61_000 + delay);
        let t1 = T0 + f64::from(delay) + 0.05;
        let candidate = |index: u32, d_dec: f64, reverse: bool| {
            tracklet(TrackletId { night, index }, &state, t1, d_dec, reverse)
        };
        let tracklets = vec![
            candidate(0, 0.0, false),
            candidate(1, 2f64.to_radians(), false),
            candidate(2, 0.0, true),
        ];
        let index = NightIndex::new(&tracklets);
        let target_ends: Vec<_> = tracklets.iter().map(ends).collect();
        let target = Target {
            night,
            tracklets: &tracklets,
            index: &index,
            observer_ref: observer(index.t_ref()),
            ends: target_ends,
        };
        let state = LinkState::default();
        let seed = Seed {
            tracklet: &seed,
            state: &state,
            ends: ends(&seed),
        };
        let (links, stats) =
            search_seed(&seed, &target, &InterNightConfig::default(), 10.0 / 1440.0);
        assert_eq!(stats.seeds, 1);
        links
    }

    #[test]
    fn a_main_belt_object_is_linked_at_one_and_fifteen_nights() {
        for delay in [1, 15] {
            let links = links_of(2.7, 0.1, 0.2, delay);
            assert_eq!(links.len(), 1, "delay {delay}: {links:?}");
            assert_eq!(links[0].candidate.index, 0);
            assert_eq!(links[0].pass, InterNightPass::First);
            assert!(links[0].chi <= 2.0);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// An object of the first pass's bands is linked to its next
        /// tracklet, and to no decoy.
        #[test]
        fn prop_a_keplerian_object_is_linked_to_its_next_tracklet(
            a in 2.3..3.5f64,
            inc in 0.0..0.3f64,
            phase in -0.5..0.5f64,
            delay in 1u32..=15,
        ) {
            let links = links_of(a, inc, phase, delay);
            prop_assert_eq!(links.len(), 1, "{:?}", links);
            prop_assert_eq!(links[0].candidate.index, 0);
        }
    }
}
