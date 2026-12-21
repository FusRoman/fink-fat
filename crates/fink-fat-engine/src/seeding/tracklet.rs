//! The tracklet: detections of one object linked within one night.
//!
//! A tracklet is what the three stages of the seeding exchange:
//!
//! - the intra-night stage builds them from the detections of a night
//!   ([`crate::seeding::intra_night`]);
//! - the inter-night stage links a tracklet of one night to the tracklets of
//!   later nights that one Keplerian orbit explains; it only uses the
//!   tracklet's first and last detections and its apparent rate
//!   ([`TrackletKinematics`]);
//! - the IOD fits an orbit to every detection of a chain of three tracklets.
//!
//! A tracklet owns copies of its detections: the nightly dataset they come
//! from is gone long before the tracklet leaves the seeding window.

use nalgebra::Vector3;
use photom::{NightId, observation_dataset::observation::Observation};

use crate::seeding::sky::{Tangent, unit};

/// Identifier of a tracklet: its night and its rank among the tracklets of
/// that night. Stable for as long as the tracklet is in the seeding window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrackletId {
    /// The night of the tracklet's detections.
    pub night: NightId,
    /// Rank of the tracklet among those of its night.
    pub index: u32,
}

/// The intra-night pass that made a tracklet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntraNightPass {
    /// The first pass, over every detection, up to the population-wide speed.
    First,
    /// The second pass, over the detections the first one left alone, up to
    /// a higher speed (fast movers).
    Second,
}

/// One end of a tracklet: its first or its last detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackletEnd {
    /// Epoch of the detection, MJD (TT).
    pub epoch: f64,
    /// Right ascension, in radians.
    pub ra: f64,
    /// Declination, in radians.
    pub dec: f64,
    /// Unit vector of the direction (equatorial J2000).
    pub direction: Vector3<f64>,
    /// 1σ astrometric uncertainty on the sky, per axis, in radians: the
    /// quadratic mean of `σ_ra·cos δ` and `σ_dec`.
    pub sigma: f64,
}

impl TrackletEnd {
    fn of(observation: &Observation) -> Self {
        let c = observation.equ_coord();
        let sigma_ra = c.ra_error * c.dec.cos();
        Self {
            epoch: observation.mjd_tt(),
            ra: c.ra,
            dec: c.dec,
            direction: unit(c.ra, c.dec),
            sigma: ((sigma_ra * sigma_ra + c.dec_error * c.dec_error) / 2.0).sqrt(),
        }
    }
}

/// What the inter-night search knows of a tracklet: its two ends and its
/// apparent motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackletKinematics {
    /// The first detection.
    pub first: TrackletEnd,
    /// The last detection.
    pub last: TrackletEnd,
    /// Apparent rate along the local east, in rad/day, measured in the
    /// tangent plane of the first detection.
    pub rate_ra: f64,
    /// Apparent rate along the local north, in rad/day.
    pub rate_dec: f64,
    /// 1σ uncertainty of the rate on each axis, in rad/day, from the
    /// uncertainties of the two ends.
    pub rate_sigma: f64,
}

impl TrackletKinematics {
    /// Apparent rate, in rad/day.
    pub fn rate(&self) -> f64 {
        self.rate_ra.hypot(self.rate_dec)
    }

    /// Time between the first and last detections, in days.
    pub fn span(&self) -> f64 {
        self.last.epoch - self.first.epoch
    }
}

/// Detections of one object linked within one night.
#[derive(Clone, Debug)]
pub struct Tracklet {
    /// The tracklet's identifier.
    pub id: TrackletId,
    /// Every detection, sorted by `(epoch, id)`; at least two, at distinct
    /// epochs.
    pub detections: Vec<Observation>,
    /// Ends and apparent motion.
    pub kinematics: TrackletKinematics,
    /// Mean apparent magnitude of the detections.
    pub mean_magnitude: f64,
    /// Magnitude of the last detection minus that of the first.
    pub magnitude_change: f64,
    /// The intra-night pass that made it.
    pub pass: IntraNightPass,
    /// Log-likelihood ratio of its first link (same object against a chance
    /// neighbour), when the linking computed one.
    pub first_link_llr: Option<f64>,
}

impl Tracklet {
    /// A tracklet from its detections.
    ///
    /// # Arguments
    ///
    /// - `id` — its identifier.
    /// - `detections` — its detections, in any order; they are sorted by
    ///   `(epoch, id)`.
    /// - `pass`, `first_link_llr` — how the intra-night linking made it.
    ///
    /// # Returns
    ///
    /// `None` with fewer than two detections, or when the first and last
    /// share their epoch (no apparent motion can be measured).
    pub fn new(
        id: TrackletId,
        mut detections: Vec<Observation>,
        pass: IntraNightPass,
        first_link_llr: Option<f64>,
    ) -> Option<Self> {
        detections.sort_unstable();
        let (first, last) = (detections.first()?, detections.last()?);
        let span = last.mjd_tt() - first.mjd_tt();
        if span <= 0.0 {
            return None;
        }
        let (first_end, last_end) = (TrackletEnd::of(first), TrackletEnd::of(last));
        let (xi, eta) = Tangent::new(first_end.ra, first_end.dec).offsets(&last_end.direction);
        let kinematics = TrackletKinematics {
            first: first_end,
            last: last_end,
            rate_ra: xi / span,
            rate_dec: eta / span,
            rate_sigma: first_end.sigma.hypot(last_end.sigma) / span,
        };
        let mean_magnitude = detections
            .iter()
            .map(|o| o.photometry().magnitude)
            .sum::<f64>()
            / detections.len() as f64;
        let magnitude_change = last.photometry().magnitude - first.photometry().magnitude;
        Some(Self {
            id,
            detections,
            kinematics,
            mean_magnitude,
            magnitude_change,
            pass,
            first_link_llr,
        })
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Synthetic detections for the seeding's tests.

    use photom::{
        coordinates::equatorial::EquCoord,
        observation_dataset::{ObsDataset, observation::ObservationInput},
        observer::dataset::ObserverId,
        photometry::{Filter, Photometry},
    };

    /// `(id, ra, dec, mjd_tt, magnitude)` → one dataset, 0.1″ errors, Rubin
    /// (X05), observations in input order.
    pub fn dataset(rows: &[(u64, f64, f64, f64, f64)]) -> ObsDataset {
        let error = 0.1 * crate::seeding::sky::ARCSEC;
        let inputs = rows
            .iter()
            .map(|&(id, ra, dec, mjd_tt, magnitude)| {
                ObservationInput::new(
                    id,
                    EquCoord::new(ra, error, dec, error),
                    Photometry {
                        magnitude,
                        error: 0.1,
                        filter: Filter::Int(1),
                    },
                    mjd_tt,
                    Some(ObserverId::MpcCode(*b"X05")),
                )
            })
            .collect();
        ObsDataset::empty()
            .push_observation(inputs)
            .expect("unique ids")
            .0
    }
}

#[cfg(test)]
mod tests {
    use photom::observation_dataset::observation::Observation;
    use proptest::prelude::*;

    use super::{test_support::dataset, *};
    use crate::seeding::sky::ARCSEC;

    fn id() -> TrackletId {
        TrackletId {
            night: NightId(60000),
            index: 0,
        }
    }

    #[test]
    fn rate_of_an_eastward_motion() {
        let ds = dataset(&[
            (0, 1.0, 0.0, 60000.0, 20.0),
            (1, 1.0 + 1e-4, 0.0, 60000.02, 20.5),
        ]);
        let detections: Vec<Observation> = ds.iter_observations().cloned().collect();
        let t = Tracklet::new(id(), detections, IntraNightPass::First, None).unwrap();
        assert!((t.kinematics.rate_ra - 1e-4 / 0.02).abs() < 1e-10);
        assert!(t.kinematics.rate_dec.abs() < 1e-12);
        assert!((t.kinematics.first.sigma - 0.1 * ARCSEC).abs() < 1e-15);
        assert!((t.magnitude_change - 0.5).abs() < 1e-12);
        assert!((t.mean_magnitude - 20.25).abs() < 1e-12);
    }

    #[test]
    fn one_detection_or_one_epoch_is_no_tracklet() {
        let ds = dataset(&[(0, 1.0, 0.0, 60000.0, 20.0), (1, 1.0, 0.0, 60000.0, 20.0)]);
        let all: Vec<Observation> = ds.iter_observations().cloned().collect();
        assert!(Tracklet::new(id(), all[..1].to_vec(), IntraNightPass::First, None).is_none());
        assert!(Tracklet::new(id(), all, IntraNightPass::First, None).is_none());
    }

    proptest! {
        /// The detections come out sorted, and the ends are the extreme
        /// epochs, whatever the input order.
        #[test]
        fn prop_detections_are_sorted_and_ends_are_extremes(
            times in prop::collection::vec(0.0..0.2f64, 2..8),
        ) {
            let rows: Vec<_> = times
                .iter()
                .enumerate()
                .map(|(i, &t)| (i as u64, 1.0 + t * 1e-3, 0.1, 60000.0 + t, 20.0))
                .collect();
            let ds = dataset(&rows);
            let mut detections: Vec<Observation> = ds.iter_observations().cloned().collect();
            detections.reverse();
            if let Some(t) = Tracklet::new(id(), detections, IntraNightPass::First, None) {
                prop_assert!(t.detections.windows(2).all(|w| w[0] <= w[1]));
                let (lo, hi) = times.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                prop_assert!((t.kinematics.first.epoch - (60000.0 + lo)).abs() < 1e-12);
                prop_assert!((t.kinematics.last.epoch - (60000.0 + hi)).abs() < 1e-12);
            }
        }
    }
}
