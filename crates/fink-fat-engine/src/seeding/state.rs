//! The seeding's state across nights ([`SeedingState`]).
//!
//! It travels with the [`BranchCollection`](crate::topocentric_kf::branching::BranchCollection)
//! from night to night and into the engine snapshot. Everything else the
//! seeding uses is either read-only (configuration, link prior, ephemerides)
//! or derived from this state and rebuilt after a restart (sky indexes,
//! observer geometry).

use crate::seeding::store::{TrackletStore, TrackletStoreSnapshot};

/// The seeding's state: the window of recent tracklets and their links.
#[derive(Clone, Debug, Default)]
pub struct SeedingState {
    store: TrackletStore,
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

    /// The state as it is written in the engine snapshot.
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
        })
    }
}

/// A [`SeedingState`] as written in the engine snapshot.
#[derive(Clone, Debug, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SeedingStateSnapshot {
    store: TrackletStoreSnapshot,
}
