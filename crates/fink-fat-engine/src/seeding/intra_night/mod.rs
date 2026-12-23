//! Intra-night linking: the detections of one night → tracklets.
//!
//! # Algorithm
//!
//! [`IntraNightLinker::link_night`] runs up to two passes of a chronological
//! sweep:
//!
//! 1. **First pass**, over every detection, up to the first pass's speed
//!    (40′/day by default). Each detection of an exposure extends the track
//!    the gates and the matcher prefer, or starts a new one.
//! 2. **Second pass**, over the detections the first pass left alone, up to
//!    a higher speed (300′/day by default): the fast movers, mostly
//!    near-Earth objects. Its links are ranked by their log-likelihood ratio
//!    ([`prior`]), scored with the fast population, and its tracks whose
//!    first link is not likely enough are undone, which guards against
//!    chance pairs of false alerts.
//!
//! The tracks of two detections or more whose first and last detections are
//! at least `min_span` apart become [`Tracklet`]s; the others are dropped.
//!
//! # Determinism
//!
//! The detections are sorted by `(epoch, id)` before the sweep, and the
//! tracklets are numbered in the order of their first detection: the result
//! does not depend on the order of the input.

pub mod assignment;
pub mod config;
mod gates;
pub mod prior;
pub mod prior_file;
mod sweep;
mod track_fit;

use photom::{NightId, observation_dataset::observation::Observation};

use self::sweep::{Pass, Track, sweep};
pub use self::{
    config::{FallbackRank, IntraNightConfig, LinkCost, Matcher, PassConfig, SecondPassConfig},
    prior::{LinkPrior, Population, PriorCalibration},
    prior_file::{
        LinkPriorFile, LinkPriorFileError, PriorProvenance, decode_link_prior, encode_link_prior,
    },
};
use crate::{
    engine_config::{Validate, error::ValidationErrors},
    seeding::tracklet::{IntraNightPass, Tracklet, TrackletId},
};

/// Why an [`IntraNightLinker`] cannot be built.
#[derive(Debug, thiserror::Error)]
pub enum IntraNightError {
    /// The configuration is invalid.
    #[error("intra-night {0}")]
    InvalidConfig(ValidationErrors),
    /// The configuration ranks or filters links by likelihood, but no link
    /// prior was given.
    #[error(
        "the intra-night configuration needs the link prior (a pass with `cost: llr`, or \
         `second_pass.keep_min_llr`): set `intra_night.prior_file` to a file made by \
         `fink-fat-eval prior calibrate`"
    )]
    MissingLinkPrior,
}

/// Counts of one night's linking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntraNightStats {
    /// Detections given.
    pub detections: usize,
    /// Tracklets of the first pass.
    pub first_pass_tracklets: usize,
    /// Tracklets of the second pass.
    pub second_pass_tracklets: usize,
    /// Tracks of the second pass undone by `keep_min_llr`.
    pub second_pass_undone: usize,
    /// Tracks of two detections or more dropped as shorter than `min_span`.
    pub too_short: usize,
    /// Detections in a tracklet.
    pub linked_detections: usize,
}

/// The tracklets of one night and the counts of their making.
#[derive(Clone, Debug)]
pub struct IntraNightOutput {
    /// The tracklets, numbered `0..` in the order of their first detection.
    pub tracklets: Vec<Tracklet>,
    /// Counts.
    pub stats: IntraNightStats,
}

/// The intra-night linker: a validated configuration and its link prior.
///
/// Read-only once built: one linker serves every night, from any thread.
#[derive(Clone, Debug)]
pub struct IntraNightLinker {
    config: IntraNightConfig,
    prior: Option<LinkPrior>,
}

impl IntraNightLinker {
    /// A linker of the configuration `config`, scoring links with `prior`.
    ///
    /// # Errors
    ///
    /// - [`IntraNightError::InvalidConfig`] when `config` does not validate;
    /// - [`IntraNightError::MissingLinkPrior`] when `config` ranks or filters
    ///   links by likelihood ([`IntraNightConfig::needs_prior`]) and `prior`
    ///   is `None`.
    pub fn new(
        config: IntraNightConfig,
        prior: Option<LinkPrior>,
    ) -> Result<Self, IntraNightError> {
        config
            .validate()
            .map_err(|e| IntraNightError::InvalidConfig(ValidationErrors(e)))?;
        if config.needs_prior() && prior.is_none() {
            return Err(IntraNightError::MissingLinkPrior);
        }
        Ok(Self { config, prior })
    }

    /// The configuration.
    pub fn config(&self) -> &IntraNightConfig {
        &self.config
    }

    /// The link prior, if any.
    pub fn prior(&self) -> Option<&LinkPrior> {
        self.prior.as_ref()
    }

    /// Link the detections of one night into tracklets.
    ///
    /// # Arguments
    ///
    /// - `night` — the night, which numbers the tracklets.
    /// - `observations` — its detections, in any order, each once.
    ///
    /// # Returns
    ///
    /// The tracklets, each holding copies of its detections, and the counts.
    /// No detection is in two tracklets.
    pub fn link_night(&self, night: NightId, observations: &[&Observation]) -> IntraNightOutput {
        let mut sorted = observations.to_vec();
        sorted.sort_unstable();
        let mut stats = IntraNightStats {
            detections: sorted.len(),
            ..IntraNightStats::default()
        };

        let first = Pass {
            config: &self.config,
            pass: self.config.first_pass,
            population: self.prior.as_ref().map(|p| &p.all),
        };
        let all: Vec<usize> = (0..sorted.len()).collect();
        let mut groups: Vec<(Track, IntraNightPass)> = Vec::new();
        let mut alone: Vec<usize> = Vec::new();
        for track in sweep(&sorted, &all, &first) {
            if track.members.len() >= 2 {
                groups.push((track, IntraNightPass::First));
            } else {
                alone.push(track.members[0]);
            }
        }

        if let Some(second_config) = &self.config.second_pass {
            alone.sort_unstable();
            let second = Pass {
                config: &self.config,
                pass: second_config.pass(),
                population: self.prior.as_ref().map(|p| &p.fast),
            };
            for track in sweep(&sorted, &alone, &second) {
                if track.members.len() < 2 {
                    continue;
                }
                let kept = second_config
                    .keep_min_llr
                    .is_none_or(|keep| track.first_link_llr > keep);
                if kept {
                    groups.push((track, IntraNightPass::Second));
                } else {
                    stats.second_pass_undone += 1;
                }
            }
        }

        let epoch = |i: usize| sorted[i].mjd_tt();
        groups.retain(|(track, _)| {
            let (first, last) = (track.members[0], track.members[track.members.len() - 1]);
            let span = epoch(last) - epoch(first);
            let long_enough = span > 0.0 && span >= self.config.min_span;
            if !long_enough {
                stats.too_short += 1;
            }
            long_enough
        });
        groups.sort_unstable_by_key(|(track, _)| track.members[0]);

        let tracklets: Vec<Tracklet> = groups
            .into_iter()
            .enumerate()
            .map(|(index, (track, pass))| {
                match pass {
                    IntraNightPass::First => stats.first_pass_tracklets += 1,
                    IntraNightPass::Second => stats.second_pass_tracklets += 1,
                }
                stats.linked_detections += track.members.len();
                let id = TrackletId {
                    night,
                    index: u32::try_from(index).expect("fewer than 2³² tracklets in a night"),
                };
                let detections = track.members.iter().map(|&i| sorted[i].clone()).collect();
                let llr = track.first_link_llr;
                Tracklet::new(id, detections, pass, (!llr.is_nan()).then_some(llr))
                    .expect("two detections or more, at distinct epochs")
            })
            .collect();
        IntraNightOutput { tracklets, stats }
    }
}

#[cfg(test)]
mod tests {
    use photom::{
        observation_dataset::observation::Observation,
        observation_dataset::{ObsDataset, ObsId},
    };
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::{sky::ARCMIN, tracklet::test_support::dataset};

    const NIGHT: NightId = NightId(60000);

    /// The prototype's test settings: 15-minute gaps, 0.02 rad/day,
    /// 1 magnitude, no model error, no minimum span, no second pass.
    fn config() -> IntraNightConfig {
        IntraNightConfig {
            max_mag_difference: 1.0,
            model_sigma: 0.0,
            fallback_rank: FallbackRank::Dt,
            matcher: Matcher::Greedy,
            min_span: 0.0,
            first_pass: PassConfig {
                max_dt: 15.0 / 1440.0,
                max_angular_speed: 0.02,
                cost: LinkCost::Gates,
                min_llr: 0.0,
            },
            second_pass: None,
            ..IntraNightConfig::default()
        }
    }

    /// The ids of the detections of each tracklet.
    fn link(ds: &ObsDataset, config: &IntraNightConfig) -> Vec<Vec<ObsId>> {
        let observations: Vec<&Observation> = ds.iter_observations().collect();
        IntraNightLinker::new(config.clone(), None)
            .unwrap()
            .link_night(NIGHT, &observations)
            .tracklets
            .into_iter()
            .map(|t| t.detections.iter().map(|o| *o.id()).collect())
            .collect()
    }

    /// Detection 2 is nearest to track 1, detection 3 can only reach track
    /// 1: one by one, 2 takes track 1 and 3 is left alone; together, both
    /// link.
    #[test]
    fn assignment_resolves_a_conflict() {
        let t2 = 60000.0 + 10.0 / 1440.0;
        let ds = dataset(&[
            (0, 1.0, 0.0, 60000.0, 20.0),
            (1, 1.0 + 2e-4, 0.0, 60000.0, 20.0),
            (2, 1.0 + 1.1e-4, 0.0, t2, 20.0),
            (3, 1.0 + 3.2e-4, 0.0, t2, 20.0),
        ]);
        let mut c = config();
        c.fallback_rank = FallbackRank::DtSep;
        assert_eq!(link(&ds, &c), vec![vec![1, 2]]);
        c.matcher = Matcher::Assign;
        assert_eq!(link(&ds, &c), vec![vec![0, 2], vec![1, 3]]);
    }

    /// A pair too fast for the first pass is made by the second one.
    #[test]
    fn second_pass_links_the_rest() {
        let t2 = 60000.0 + 10.0 / 1440.0;
        let ds = dataset(&[
            (0, 1.0, 0.2, 60000.0, 20.0),
            (1, 1.5, 0.2, 60000.0, 20.0),
            (2, 1.0 + 1e-5, 0.2, t2, 20.0),
            (3, 1.5 + 5e-4, 0.2, t2, 20.0),
        ]);
        let mut c = config();
        assert_eq!(link(&ds, &c), vec![vec![0, 2]]);
        c.second_pass = Some(SecondPassConfig {
            max_dt: 15.0 / 1440.0,
            max_angular_speed: 0.1,
            cost: LinkCost::Gates,
            min_llr: 0.0,
            keep_min_llr: None,
        });
        assert_eq!(link(&ds, &c), vec![vec![0, 2], vec![1, 3]]);
    }

    /// Two tracks of the first exposure, one detection of the second at the
    /// same gap: `dt` keeps the first found, `dt_sep` and `sep` the nearest.
    #[test]
    fn fallback_tie_broken_by_separation() {
        let t2 = 60000.0 + 10.0 / 1440.0;
        let ds = dataset(&[
            (0, 1.0, 0.2, 60000.0, 20.0),
            (1, 1.0 + 2e-5, 0.2, 60000.0, 20.0),
            (2, 1.0 + 2.5e-5, 0.2, t2, 20.0),
        ]);
        let mut c = config();
        c.fallback_rank = FallbackRank::DtSep;
        assert_eq!(link(&ds, &c), vec![vec![1, 2]]);
        c.fallback_rank = FallbackRank::Sep;
        assert_eq!(link(&ds, &c), vec![vec![1, 2]]);
        c.fallback_rank = FallbackRank::Dt;
        let dt = link(&ds, &c);
        assert!(dt == vec![vec![0, 2]] || dt == vec![vec![1, 2]]);
    }

    #[test]
    fn two_observations_make_one_tracklet() {
        let ds = dataset(&[
            (0, 1.0, 0.2, 60000.0, 20.0),
            (1, 1.0 + 1e-5, 0.2 + 1e-5, 60000.0 + 5.0 / 1440.0, 20.05),
        ]);
        assert_eq!(link(&ds, &config()), vec![vec![0, 1]]);
    }

    #[test]
    fn dense_revisits_collapse_to_one_tracklet() {
        let (t0, step, rate) = (60000.0, 0.003, 1e-4);
        let mut rows: Vec<_> = (0..6u64)
            .map(|k| {
                let t = t0 + k as f64 * step;
                (k, 1.0 + rate * (t - t0), 0.3, t, 20.0)
            })
            .collect();
        rows.extend(
            (0..3u64).map(|k| (100 + k, 4.0, -0.5, t0 + k as f64 * step * 2.0 + 0.001, 19.0)),
        );
        let ds = dataset(&rows);
        assert_eq!(
            link(&ds, &config()),
            vec![vec![0, 1, 2, 3, 4, 5], vec![100, 101, 102]]
        );
    }

    #[test]
    fn excessive_speed_is_rejected() {
        let ds = dataset(&[
            (0, 1.0, 0.2, 60000.0, 20.0),
            (1, 1.5, 0.2, 60000.0 + 1.0 / 1440.0, 20.0),
        ]);
        assert!(link(&ds, &config()).is_empty());
    }

    #[test]
    fn short_tracklets_are_dropped() {
        let ds = dataset(&[
            (0, 1.0, 0.2, 60000.0, 20.0),
            (1, 1.0 + 1e-5, 0.2, 60000.0 + 5.0 / 1440.0, 20.0),
        ]);
        let c = IntraNightConfig {
            min_span: 10.0 / 1440.0,
            ..config()
        };
        let observations: Vec<&Observation> = ds.iter_observations().collect();
        let output = IntraNightLinker::new(c, None)
            .unwrap()
            .link_night(NIGHT, &observations);
        assert!(output.tracklets.is_empty());
        assert_eq!(output.stats.too_short, 1);
    }

    #[test]
    fn the_default_configuration_needs_the_prior() {
        assert!(matches!(
            IntraNightLinker::new(IntraNightConfig::default(), None),
            Err(IntraNightError::MissingLinkPrior)
        ));
        let invalid = IntraNightConfig {
            residual_sigma: f64::NAN,
            ..config()
        };
        assert!(matches!(
            IntraNightLinker::new(invalid, None),
            Err(IntraNightError::InvalidConfig(_))
        ));
    }

    /// A prior learned on objects of 5′ to 600′ per day.
    fn prior() -> LinkPrior {
        let mut calibration = PriorCalibration::new(40.0 * ARCMIN, 5.0 / 24.0);
        let dt = 20.0 / 1440.0;
        for k in 0..400u64 {
            let speed = 5.0 * ARCMIN * 120f64.powf(k as f64 / 400.0);
            let mag = 18.0 + (k % 50) as f64 * 0.1;
            let ds = dataset(&[
                (2 * k, 1.0, 0.1, 60000.0, mag),
                (2 * k + 1, 1.0 + speed * dt, 0.1, 60000.0 + dt, mag),
            ]);
            let o: Vec<&Observation> = ds.iter_observations().collect();
            calibration.add_magnitude(o[0].photometry().magnitude);
            calibration.add_magnitude(o[1].photometry().magnitude);
            calibration.add_first_pair(o[0], o[1]);
        }
        calibration.finish()
    }

    /// Objects on straight lines, revisited a few times, plus scattered
    /// lone detections: `(id, ra, dec, mjd, mag)` rows.
    fn night() -> impl Strategy<Value = Vec<(u64, f64, f64, f64, f64)>> {
        let object = (
            0.5..0.6f64,
            0.1..0.2f64,
            -0.05..0.05f64,
            -0.05..0.05f64,
            prop::collection::btree_set(0u32..12, 1..5),
            18.0..22.0f64,
        );
        (
            prop::collection::vec(object, 1..12),
            prop::collection::vec((0.5..0.6f64, 0.1..0.2f64, 0u32..12, 18.0..22.0f64), 0..20),
        )
            .prop_map(|(objects, lone)| {
                let mut rows = Vec::new();
                let mut id = 0u64;
                for (ra, dec, rate_ra, rate_dec, visits, mag) in objects {
                    for visit in visits {
                        let t = visit as f64 * 8.0 / 1440.0;
                        rows.push((id, ra + rate_ra * t, dec + rate_dec * t, 60000.0 + t, mag));
                        id += 1;
                    }
                }
                for (ra, dec, visit, mag) in lone {
                    rows.push((id, ra, dec, 60000.0 + visit as f64 * 8.0 / 1440.0, mag));
                    id += 1;
                }
                rows
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// With the production settings: the tracklets do not depend on the
        /// input order, no detection is in two tracklets, and the counts add
        /// up.
        #[test]
        fn prop_order_independent_and_disjoint(rows in night(), seed in any::<u64>()) {
            let ds = dataset(&rows);
            let linker = IntraNightLinker::new(IntraNightConfig::default(), Some(prior())).unwrap();
            let mut observations: Vec<&Observation> = ds.iter_observations().collect();
            let forward = linker.link_night(NIGHT, &observations);
            // A seeded shuffle.
            let mut state = seed | 1;
            for i in (1..observations.len()).rev() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                observations.swap(i, (state % (i as u64 + 1)) as usize);
            }
            let shuffled = linker.link_night(NIGHT, &observations);
            let ids = |o: &IntraNightOutput| -> Vec<Vec<ObsId>> {
                o.tracklets.iter().map(|t| t.detections.iter().map(|d| *d.id()).collect()).collect()
            };
            prop_assert_eq!(ids(&forward), ids(&shuffled));
            prop_assert_eq!(forward.stats, shuffled.stats);

            let mut seen = std::collections::HashSet::new();
            for (k, t) in forward.tracklets.iter().enumerate() {
                prop_assert_eq!(t.id, TrackletId { night: NIGHT, index: k as u32 });
                prop_assert!(t.kinematics.span() >= linker.config().min_span);
                for d in &t.detections {
                    prop_assert!(seen.insert(*d.id()));
                }
            }
            prop_assert_eq!(forward.stats.linked_detections, seen.len());
            prop_assert_eq!(
                forward.stats.first_pass_tracklets + forward.stats.second_pass_tracklets,
                forward.tracklets.len()
            );
        }
    }
}
