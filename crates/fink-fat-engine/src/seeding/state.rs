//! The seeding's state across nights ([`SeedingState`]) and the closing of
//! a night ([`SeedingState::close_night`]).
//!
//! The state travels with the
//! [`BranchCollection`](crate::topocentric_kf::branching::BranchCollection)
//! from night to night and into the engine snapshot. Everything else the
//! seeding uses is either read-only ([`SeedingContext`], ephemerides) or
//! derived from this state and rebuilt after a restart (sky indexes,
//! observer geometry).

use std::collections::HashSet;

use fink_fat_orbit::ObserverGeometry;
use photom::{NightId, observation_dataset::observation::Observation};

use crate::{
    seeding::{
        context::SeedingContext,
        error::SeedingError,
        inter_night::InterNightStats,
        intra_night::IntraNightStats,
        iod::{ChainFitter, IodStats, SeedOrbit, fit_chains},
        store::{EvictionStats, TrackletStore, TrackletStoreSnapshot},
    },
    topocentric_kf::observer_state::EphemState,
};

/// The seeding's state: the window of recent tracklets and their links,
/// and the observer states of their detections.
#[derive(Clone, Debug, Default)]
pub struct SeedingState {
    store: TrackletStore,
    /// Observer states of every detection of `store`. Derived: empty after
    /// a restart, rebuilt by the next [`SeedingState::close_night`].
    geometry: ObserverGeometry,
}

/// The counts of one night's seeding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeedingReport {
    /// The night.
    pub night: NightId,
    /// The intra-night linking.
    pub intra_night: IntraNightStats,
    /// Observer states computed tonight.
    pub observer_states: usize,
    /// The inter-night search.
    pub inter_night: InterNightStats,
    /// Links found tonight.
    pub links: usize,
    /// The orbit determination of the chains completed tonight.
    pub iod: IodStats,
    /// The nights that left the window.
    pub eviction: EvictionStats,
    /// Tracklets in the window after the night, kept aside included.
    pub tracklets_held: usize,
}

/// What the seeding of a night gives: the orbits of new objects.
#[derive(Clone, Debug)]
pub struct NightSeeds {
    /// One orbit per new object, by increasing RMS; their tracklets are
    /// consumed.
    pub orbits: Vec<SeedOrbit>,
    /// The counts.
    pub report: SeedingReport,
}

impl SeedingState {
    /// The window of recent tracklets.
    pub fn store(&self) -> &TrackletStore {
        &self.store
    }

    /// The window of recent tracklets, to change.
    pub fn store_mut(&mut self) -> &mut TrackletStore {
        &mut self.store
    }

    /// The observer states of the detections of the window.
    pub fn geometry(&self) -> &ObserverGeometry {
        &self.geometry
    }

    /// Seed the night `night`: link its detections into tracklets, search
    /// them for the seeds of the window, fit the chains completed tonight
    /// and return the orbits of the new objects.
    ///
    /// The tracklets of the chains returned are consumed, and the nights
    /// too old to seed the next night leave the window.
    ///
    /// # Arguments
    ///
    /// - `context` — the seeding's read-only context.
    /// - `ephemerides` — planetary ephemeris and UT1 data (the Kalman
    ///   context's).
    /// - `night` — the night, after every night seeded so far.
    /// - `observations` — the night's detections no lineage claimed, in any
    ///   order.
    ///
    /// # Returns
    ///
    /// The orbits and the counts. The result does not depend on the order
    /// of `observations` nor on the number of threads.
    ///
    /// # Errors
    ///
    /// [`SeedingError::NightNotAfterLast`] for a night already seeded (the
    /// state is unchanged then); [`SeedingError::Geometry`] when an observer
    /// state cannot be computed. The other variants are broken invariants.
    pub fn close_night(
        &mut self,
        context: &SeedingContext,
        ephemerides: &EphemState,
        night: NightId,
        observations: &[&Observation],
    ) -> Result<NightSeeds, SeedingError> {
        if let Some(last) = self.store.last_night()
            && night <= last
        {
            return Err(SeedingError::NightNotAfterLast { night, last });
        }
        let mut report = SeedingReport {
            night,
            ..SeedingReport::default()
        };
        report.observer_states = self.restore_geometry(ephemerides)?;

        let intra = context.intra_night().link_night(night, observations);
        report.intra_night = intra.stats;
        let detections: Vec<&Observation> = intra
            .tracklets
            .iter()
            .flat_map(|t| t.detections.iter())
            .collect();
        report.observer_states += self
            .geometry
            .insert(&detections, &ephemerides.jpl, &ephemerides.ut1_provider)
            .map_err(|e| SeedingError::Geometry(Box::new(e)))?;
        self.store.insert_night(night, intra.tracklets)?;

        let inter = context
            .inter_night()
            .search_night(&self.store, night, &self.geometry)?;
        report.inter_night = inter.stats;
        report.links = inter.links.len();
        let chains = self.store.record_links(night, &inter.records())?;

        let fitter = ChainFitter {
            gauss: context.gauss(),
            error_model: context.error_model(),
            geometry: &self.geometry,
            jpl: &ephemerides.jpl,
            max_normalized_rms: context.config().iod.max_normalized_rms,
        };
        let (orbits, iod) = fit_chains(&chains, &self.store, &fitter)?;
        report.iod = iod;
        self.store
            .consume(orbits.iter().flat_map(|o| o.chain.tracklets()));

        let window = context.config().inter_night.window();
        report.eviction = self
            .store
            .evict_before(NightId((night.0 + 1).saturating_sub(window)));
        let epochs: HashSet<u64> = self
            .store
            .all_tracklets()
            .flat_map(|t| t.detections.iter().map(|o| o.mjd_tt().to_bits()))
            .collect();
        self.geometry.retain(|t| epochs.contains(&t.to_bits()));
        report.tracklets_held = self.store.len() + self.store.n_kept_aside();
        Ok(NightSeeds { orbits, report })
    }

    /// After a restart, compute the observer states of every detection of
    /// the store; nothing to do otherwise.
    ///
    /// # Returns
    ///
    /// The number of states computed.
    fn restore_geometry(&mut self, ephemerides: &EphemState) -> Result<usize, SeedingError> {
        if !self.geometry.is_empty() {
            return Ok(0);
        }
        let detections: Vec<&Observation> = self
            .store
            .all_tracklets()
            .flat_map(|t| t.detections.iter())
            .collect();
        if detections.is_empty() {
            return Ok(0);
        }
        self.geometry
            .insert(&detections, &ephemerides.jpl, &ephemerides.ut1_provider)
            .map_err(|e| SeedingError::Geometry(Box::new(e)))
    }

    /// The state as it is written in the engine snapshot (the observer
    /// geometry is not: it is rebuilt).
    pub fn to_snapshot(&self) -> SeedingStateSnapshot {
        SeedingStateSnapshot {
            store: self.store.to_snapshot(),
        }
    }

    /// The state of a snapshot.
    ///
    /// # Errors
    ///
    /// A message when the snapshot is inconsistent
    /// ([`TrackletStore::from_snapshot`]).
    pub fn from_snapshot(snapshot: SeedingStateSnapshot) -> Result<Self, String> {
        Ok(Self {
            store: TrackletStore::from_snapshot(snapshot.store)?,
            geometry: ObserverGeometry::default(),
        })
    }
}

/// A [`SeedingState`] as written in the engine snapshot.
#[derive(Clone, Debug, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SeedingStateSnapshot {
    store: TrackletStoreSnapshot,
}
