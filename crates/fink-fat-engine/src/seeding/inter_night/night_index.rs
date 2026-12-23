//! Sky index of the tracklets of one night, on their first detection.
//!
//! The tracklets are kept sorted by the declination of their first
//! detection: a cone query is a binary search on the declination band, a
//! right-ascension cut, then the caller's exact test. The index also holds
//! the night's reference epoch and the tube cells of its tracklets
//! ([`crate::seeding::inter_night::tube`]).

use nalgebra::Vector3;

use crate::seeding::{inter_night::tube::night_cells, sky::radec, tracklet::Tracklet};

/// Sky index of the tracklets of one night.
///
/// Built once, when the night enters the store; derived from the tracklets,
/// so it is not part of the snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NightIndex {
    /// `(dec, ra, position)` of each tracklet's first detection, sorted by
    /// declination; `position` is the tracklet's rank in its night.
    by_dec: Vec<(f64, f64, u32)>,
    /// Reference epoch of the night, MJD (TT): the lower median of the
    /// tracklets' first epochs (an exposure epoch). `NaN` for a night
    /// without tracklets.
    t_ref: f64,
    /// Largest distance between a tracklet's first epoch and `t_ref`, in
    /// days.
    max_dt: f64,
    /// Rank of a tracklet whose first epoch is `t_ref`: the observer's state
    /// at `t_ref` is that of its first detection. `None` without tracklets.
    reference: Option<u32>,
    /// `(cell, rank)` of each tracklet's first detection moved to `t_ref` by
    /// its own rate, sorted: the candidates of a tube query.
    cells: Vec<(u32, u32)>,
}

impl NightIndex {
    /// The index of `tracklets`, the tracklets of one night in rank order.
    pub fn new(tracklets: &[Tracklet]) -> Self {
        let mut by_dec: Vec<(f64, f64, u32)> = tracklets
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let first = &t.kinematics.first;
                (first.dec, first.ra, k as u32)
            })
            .collect();
        by_dec.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        // (epoch, rank), sorted: the lower median is an exposure epoch, and
        // its tracklet the reference one.
        let mut epochs: Vec<(f64, u32)> = tracklets
            .iter()
            .enumerate()
            .map(|(k, t)| (t.kinematics.first.epoch, k as u32))
            .collect();
        epochs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (t_ref, max_dt, reference) = match (epochs.first(), epochs.last()) {
            (Some(&(lo, _)), Some(&(hi, _))) => {
                let (t_ref, rank) = epochs[(epochs.len() - 1) / 2];
                (t_ref, (t_ref - lo).max(hi - t_ref), Some(rank))
            }
            _ => (f64::NAN, 0.0, None),
        };
        let cells = if reference.is_some() {
            night_cells(tracklets, t_ref)
        } else {
            Vec::new()
        };
        Self {
            by_dec,
            t_ref,
            max_dt,
            reference,
            cells,
        }
    }

    /// Rank of a tracklet whose first detection is at
    /// [`NightIndex::t_ref`]; `None` without tracklets.
    pub fn reference(&self) -> Option<u32> {
        self.reference
    }

    /// `(cell, rank)` of the tracklets at [`NightIndex::t_ref`], sorted by
    /// cell, for the tube queries.
    pub(crate) fn cells(&self) -> &[(u32, u32)] {
        &self.cells
    }

    /// Reference epoch of the night, MJD (TT); `NaN` without tracklets.
    pub fn t_ref(&self) -> f64 {
        self.t_ref
    }

    /// Largest distance between a tracklet's first epoch and
    /// [`NightIndex::t_ref`], in days.
    pub fn max_dt(&self) -> f64 {
        self.max_dt
    }

    /// Number of indexed tracklets.
    pub fn len(&self) -> usize {
        self.by_dec.len()
    }

    /// Whether the night has no tracklet.
    pub fn is_empty(&self) -> bool {
        self.by_dec.is_empty()
    }

    /// Ranks of the tracklets whose first detection may be within `radius`
    /// (radians) of the direction `centre`, and that pass `keep`.
    ///
    /// The cut is a declination band and a right-ascension band that contain
    /// the cone: every tracklet within `radius` is returned, some further
    /// ones too. The ranks come in declination order.
    pub fn query(
        &self,
        centre: &Vector3<f64>,
        radius: f64,
        mut keep: impl FnMut(u32) -> bool,
    ) -> Vec<u32> {
        let (ra0, dec0) = radec(centre);
        let lo = self.by_dec.partition_point(|e| e.0 < dec0 - radius);
        let hi = self.by_dec.partition_point(|e| e.0 <= dec0 + radius);
        let cos_max = (dec0.abs() + radius)
            .min(std::f64::consts::FRAC_PI_2 - 1e-9)
            .cos();
        let dra_max = (radius / cos_max).min(std::f64::consts::PI);
        self.by_dec[lo..hi]
            .iter()
            .filter(|(_, ra, _)| {
                let d = (ra - ra0).rem_euclid(std::f64::consts::TAU);
                d.min(std::f64::consts::TAU - d) <= dra_max
            })
            .map(|e| e.2)
            .filter(|&k| keep(k))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use photom::{NightId, observation_dataset::observation::Observation};
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::{
        sky::unit,
        tracklet::{IntraNightPass, TrackletId, test_support::dataset},
    };

    /// One tracklet per `(ra, dec, epoch)`, 20 minutes long.
    fn tracklets(starts: &[(f64, f64, f64)]) -> Vec<Tracklet> {
        let rows: Vec<_> = starts
            .iter()
            .enumerate()
            .flat_map(|(k, &(ra, dec, t))| {
                [
                    (2 * k as u64, ra, dec, t, 20.0),
                    (2 * k as u64 + 1, ra + 1e-5, dec, t + 20.0 / 1440.0, 20.0),
                ]
            })
            .collect();
        let ds = dataset(&rows);
        let obs: Vec<Observation> = ds.iter_observations().cloned().collect();
        obs.chunks(2)
            .enumerate()
            .map(|(k, pair)| {
                let id = TrackletId {
                    night: NightId(60000),
                    index: k as u32,
                };
                Tracklet::new(id, pair.to_vec(), IntraNightPass::First, None).unwrap()
            })
            .collect()
    }

    #[test]
    fn reference_epoch_is_the_lower_median() {
        let index = NightIndex::new(&tracklets(&[
            (1.0, 0.0, 60000.3),
            (1.0, 0.0, 60000.1),
            (1.0, 0.0, 60000.2),
            (1.0, 0.0, 60000.4),
        ]));
        assert!((index.t_ref() - 60000.2).abs() < 1e-9);
        assert!((index.max_dt() - 0.2).abs() < 1e-9);
        assert_eq!(index.reference(), Some(2));
        assert_eq!(index.cells().len(), 4);
        let empty = NightIndex::new(&[]);
        assert!(empty.t_ref().is_nan() && empty.reference().is_none());
    }

    #[test]
    fn query_across_ra_zero() {
        let index = NightIndex::new(&tracklets(&[
            (0.001, 0.2, 60000.1),
            (std::f64::consts::TAU - 0.001, 0.2, 60000.1),
            (1.0, 0.2, 60000.1),
        ]));
        let mut found = index.query(&unit(0.0, 0.2), 0.01, |_| true);
        found.sort_unstable();
        assert_eq!(found, vec![0, 1]);
        assert_eq!(index.query(&unit(0.0, 0.2), 0.01, |k| k != 0), vec![1]);
    }

    proptest! {
        /// Every tracklet within the radius is found.
        #[test]
        fn prop_query_finds_every_tracklet_in_the_cone(
            starts in prop::collection::vec(
                (0.0..std::f64::consts::TAU, -1.4..1.4f64), 1..40),
            centre in (0.0..std::f64::consts::TAU, -1.4..1.4f64),
            radius in 1e-3..0.5f64,
        ) {
            let rows: Vec<_> = starts.iter().map(|&(ra, dec)| (ra, dec, 60000.1)).collect();
            let all = tracklets(&rows);
            let index = NightIndex::new(&all);
            let c = unit(centre.0, centre.1);
            let found = index.query(&c, radius, |_| true);
            for (k, t) in all.iter().enumerate() {
                let inside = t.kinematics.first.direction.angle(&c) <= radius;
                prop_assert!(!inside || found.contains(&(k as u32)));
            }
        }
    }
}
