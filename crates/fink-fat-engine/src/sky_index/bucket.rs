//! Spatial bucket index of detections.
//!
//! Groups objects (the detections of one visit) by sky cell
//! ([`SpatialKey`]). The resulting [`BucketIndex`] is the pre-filter of the
//! visit-level candidate search of the live lineages
//! (`topocentric_kf::branching::candidate_search`): a cone query only reads
//! the cells it overlaps.
//!
//! Design goals
//! ------------
//! - **Generic**: the bucket container is parameterized over the stored
//!   object type (`Object`).
//! - **Deterministic**: members inside each bucket are sorted, enabling
//!   reproducible iteration and testing.
//! - **Zero-copy**: when built from detections, the index stores
//!   `&Observation` references rather than duplicating payloads.

use ahash::AHashMap;
use photom::observation_dataset::observation::Observation;

use crate::sky_index::spatial_binner::{SpatialBinner, SpatialKey};

use crate::logging::LogTarget;

/// Structured log events for the spatial indexing and the clutter density
/// estimation. See [`crate::logging`] for the `.emit()` pattern.
pub enum SkyIndexEvent {
    /// A visit's detections were indexed.
    IndexBuilt { n_buckets: usize, n_members: usize },
    /// A local clutter density was estimated.
    ClutterDensityEstimate {
        alerts_in_cell: usize,
        density_per_sr: f64,
    },
}

crate::impl_log_target!(
    SkyIndexEvent,
    "sky_index",
    "Spatial indexing of a visit's detections and local clutter-density estimation",
    [tracing::Level::DEBUG, tracing::Level::TRACE]
);

impl SkyIndexEvent {
    pub fn emit(&self) {
        use SkyIndexEvent::*;
        match self {
            IndexBuilt {
                n_buckets,
                n_members,
            } => tracing::debug!(
                target: SkyIndexEvent::TARGET, n_buckets, n_members, "Sky index built"
            ),
            ClutterDensityEstimate {
                alerts_in_cell,
                density_per_sr,
            } => tracing::trace!(
                target: SkyIndexEvent::TARGET, alerts_in_cell, density_per_sr, "Local clutter density estimate"
            ),
        }
    }
}

/// The objects of one sky cell.
///
/// Invariant
/// ---------
/// `members` are sorted by the total ordering of the objects; for
/// `&Observation`, by increasing observation time (`mjd_tt`), then by id.
#[derive(Clone, Debug)]
pub struct Bucket<Object> {
    /// Members of this bucket, sorted.
    pub members: Vec<Object>,
}

/// Sparse mapping `SpatialKey → Bucket<Object>`. Empty cells are not
/// stored.
#[derive(Clone, Debug, Default)]
pub struct BucketIndex<Object> {
    /// Bucketed members, by sky cell.
    pub buckets: AHashMap<SpatialKey, Bucket<Object>>,
}

/// Build a [`BucketIndex`] from detections, storing **borrowed references**.
///
/// Detections are grouped by the cell `space_binner` assigns them, then
/// sorted within each cell (by time, then id).
///
/// # Arguments
/// * `alerts` – Detections to index. They must outlive the returned index.
/// * `space_binner` – Sky tessellation.
///
/// # Returns
/// The index: every detection appears in exactly one bucket, and every
/// bucket's members are sorted.
pub fn build_alert_bucket_index<'alert_lf, Bs: SpatialBinner>(
    alerts: impl IntoIterator<Item = &'alert_lf Observation>,
    space_binner: &Bs,
) -> BucketIndex<&'alert_lf Observation> {
    let mut buckets: AHashMap<SpatialKey, Bucket<&'alert_lf Observation>> = AHashMap::new();

    for alert in alerts {
        buckets
            .entry(space_binner.key_for(alert.equ_coord()))
            .or_insert_with(|| Bucket {
                members: Vec::new(),
            })
            .members
            .push(alert);
    }

    for bucket in buckets.values_mut() {
        bucket.members.sort_unstable();
    }

    SkyIndexEvent::IndexBuilt {
        n_buckets: buckets.len(),
        n_members: buckets.values().map(|b| b.members.len()).sum(),
    }
    .emit();

    BucketIndex { buckets }
}

#[cfg(test)]
mod bucket_tests {
    use photom::{
        MJDTT,
        coordinates::equatorial::EquCoord,
        observation_dataset::{
            ObsDataset,
            observation::{Observation, ObservationInput},
        },
        photometry::{Filter, Photometry},
    };

    use super::*;

    use std::f64::consts::PI;

    /// Spatial binner that splits the sky at RA = π.
    struct SplitSpatialBinner;

    impl SpatialBinner for SplitSpatialBinner {
        fn key_for(&self, e: &EquCoord) -> SpatialKey {
            if e.ra < PI {
                SpatialKey(0)
            } else {
                SpatialKey(1)
            }
        }

        fn cell_radius(&self) -> f64 {
            1.0
        }

        fn neighbors_into(&self, _key: SpatialKey, _ang_radius: f64, _out: &mut Vec<SpatialKey>) {}
    }

    /// Helper to build a minimal `Observation` for tests.
    fn mk_obs(id: u64, ra: f64, dec: f64, mjd_tt: MJDTT) -> Observation {
        let obs_dataset = ObsDataset::empty();

        let equ = EquCoord::new(ra, 0.0, dec, 0.0);
        let phot = Photometry {
            magnitude: 20.0,
            error: 0.1,
            filter: Filter::String("r".to_string()),
        };
        let input = ObservationInput::new(id, equ, phot, mjd_tt, None);
        let (obs_dataset, obs_id) = obs_dataset.push_observation(vec![input]).unwrap();

        obs_dataset
            .get_obs_by_index(*obs_id.first().unwrap())
            .unwrap()
            .clone()
    }

    fn ids(bucket: &Bucket<&Observation>) -> Vec<u64> {
        bucket.members.iter().map(|a| *a.id()).collect()
    }

    #[test]
    fn empty_input_yields_empty_index() {
        let alerts: Vec<Observation> = Vec::new();
        let index = build_alert_bucket_index(&alerts, &SplitSpatialBinner);
        assert!(index.buckets.is_empty());
    }

    #[test]
    fn detections_are_grouped_by_cell() {
        let alerts = vec![
            mk_obs(0, 1.0, 0.0, 59000.5), // RA < π -> cell 0
            mk_obs(1, 3.5, 0.0, 59000.5), // RA > π -> cell 1
            mk_obs(2, 1.1, 0.0, 59000.5), // cell 0
        ];
        let index = build_alert_bucket_index(&alerts, &SplitSpatialBinner);

        assert_eq!(index.buckets.len(), 2);
        assert_eq!(ids(&index.buckets[&SpatialKey(0)]), vec![0, 2]);
        assert_eq!(ids(&index.buckets[&SpatialKey(1)]), vec![1]);
    }

    #[test]
    fn members_are_sorted_by_time_then_id() {
        let t_base = 59000.2;
        let alerts = vec![
            mk_obs(0, 1.0, 0.0, t_base + 0.3),
            mk_obs(1, 1.0, 0.0, t_base),       // earliest
            mk_obs(2, 1.0, 0.0, t_base + 0.3), // same time as 0, higher id
        ];
        let index = build_alert_bucket_index(&alerts, &SplitSpatialBinner);

        assert_eq!(index.buckets.len(), 1);
        assert_eq!(ids(&index.buckets[&SpatialKey(0)]), vec![1, 0, 2]);
    }
}
