//! The tracklet store: the seeding's window of recent nights.
//!
//! The store is the only state the seeding keeps from one night to the
//! next. It holds:
//!
//! - the tracklets of the recent nights, each night with its sky index
//!   ([`NightIndex`]) and the link state of each tracklet ([`LinkState`]);
//! - the links waiting to become chains: a link `A → B` makes a chain
//!   `A → B → C` with the tracklets `C` of the first night `B` is linked
//!   to, so it is kept until `B` gets its first link (or leaves the
//!   window). When a night leaves the window, its tracklets that are still
//!   the `A` of such a link are kept aside until then.
//!
//! # Life of a night `N`
//!
//! 1. [`TrackletStore::insert_night`]: the tracklets of `N`.
//! 2. The inter-night search reads the seeds of the earlier nights
//!    ([`TrackletStore::seeds`]) and the tracklets of `N`.
//! 3. [`TrackletStore::record_links`]: the links found, which returns the
//!    chains completed tonight.
//! 4. [`TrackletStore::consume`]: the tracklets of the chains that started
//!    an object: they are neither seeds nor candidates any more.
//! 5. [`TrackletStore::evict_before`]: the nights too old to seed the next
//!    night.
//!
//! The store applies no policy: the window length and the nights to evict
//! are the caller's.

use std::collections::{BTreeMap, BTreeSet};

use photom::{
    NightId,
    coordinates::equatorial::EquCoord,
    observation_dataset::{ObsDataset, observation::ObservationInput},
    observer::dataset::ObserverId,
    photometry::{Filter, Photometry},
};

use crate::seeding::{
    inter_night::NightIndex,
    tracklet::{IntraNightPass, Tracklet, TrackletId},
};

/// The inter-night search pass that found a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InterNightPass {
    /// The first pass: every seed, distant objects (1 to 100 au).
    First,
    /// The second pass: the seeds the first pass did not link, near objects
    /// (0.05 to 1 au).
    Second,
}

/// A link found by the inter-night search, as the store records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LinkRecord {
    /// The tracklet of an earlier night.
    pub seed: TrackletId,
    /// The tracklet of the night being closed.
    pub candidate: TrackletId,
    /// The pass that found it.
    pub pass: InterNightPass,
}

/// Three tracklets of three nights that the inter-night search linked in a
/// row: `a → b`, then `b → c` on the first night `b` was linked to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Chain {
    /// The first tracklet.
    pub a: TrackletId,
    /// The middle tracklet.
    pub b: TrackletId,
    /// The last tracklet, of the night being closed.
    pub c: TrackletId,
}

impl Chain {
    /// The three tracklets, in time order.
    pub fn tracklets(&self) -> [TrackletId; 3] {
        [self.a, self.b, self.c]
    }
}

/// What the seeding knows of a tracklet's links.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkState {
    /// The first night this tracklet, as a seed, was linked to (any pass).
    pub first_link: Option<NightId>,
    /// The first night this tracklet, as a seed, was linked to by the first
    /// pass. The second pass searches a seed only until then.
    pub first_pass_link: Option<NightId>,
    /// Whether a seed of an earlier night was linked to this tracklet.
    pub linked_as_candidate: bool,
    /// Whether this tracklet started an object: it is then neither a seed
    /// nor a candidate.
    pub consumed: bool,
}

/// Why the store refuses an operation.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StoreError {
    /// A night was inserted that is not after the last one.
    #[error("night {night:?} is not after the last night of the store ({last:?})")]
    NightNotAfterLast {
        /// The night given.
        night: NightId,
        /// The last night of the store.
        last: NightId,
    },
    /// A tracklet of the inserted night does not carry the identifier of
    /// its place.
    #[error("tracklet {found:?} at rank {rank} of night {night:?}")]
    MisnumberedTracklet {
        /// The night inserted.
        night: NightId,
        /// The rank of the tracklet in the given list.
        rank: usize,
        /// Its identifier.
        found: TrackletId,
    },
    /// A link names a tracklet the store does not hold, or one that may not
    /// be linked (consumed, or not a seed and candidate of the night).
    #[error("link {0:?} names an unknown, consumed or misplaced tracklet")]
    InvalidLink(LinkRecord),
}

/// Counts of one eviction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionStats {
    /// Tracklets that left the window.
    pub evicted: usize,
    /// Of those, the ones never linked, as seed or candidate, nor consumed.
    pub never_linked: usize,
    /// Of those, the ones kept aside as the first tracklet of a link still
    /// waiting to become a chain.
    pub kept_aside: usize,
}

/// The tracklets of one night.
#[derive(Clone, Debug, Default)]
struct NightTracklets {
    /// The tracklets, in rank order.
    tracklets: Vec<Tracklet>,
    /// The link state of each tracklet, in rank order.
    states: Vec<LinkState>,
    /// Their sky index.
    index: NightIndex,
}

/// The window of recent nights of tracklets and their links.
#[derive(Clone, Debug, Default)]
pub struct TrackletStore {
    /// The nights of the window.
    nights: BTreeMap<NightId, NightTracklets>,
    /// `B` → the seeds `A` linked to `B`, while `B` has no link of its own.
    awaiting: BTreeMap<TrackletId, Vec<TrackletId>>,
    /// Tracklets of evicted nights that are still an `A` of `awaiting`.
    kept_aside: BTreeMap<TrackletId, Tracklet>,
    /// The last night inserted.
    last_night: Option<NightId>,
}

impl TrackletStore {
    /// The last night inserted.
    pub fn last_night(&self) -> Option<NightId> {
        self.last_night
    }

    /// The nights of the window, oldest first.
    pub fn nights(&self) -> impl Iterator<Item = NightId> + '_ {
        self.nights.keys().copied()
    }

    /// The tracklets of `night`, in rank order (empty when the night is not
    /// in the window).
    pub fn tracklets(&self, night: NightId) -> &[Tracklet] {
        self.nights
            .get(&night)
            .map_or(&[], |n| n.tracklets.as_slice())
    }

    /// The sky index of `night`, when it is in the window.
    pub fn index(&self, night: NightId) -> Option<&NightIndex> {
        self.nights.get(&night).map(|n| &n.index)
    }

    /// The tracklet `id`, in the window or kept aside.
    pub fn get(&self, id: TrackletId) -> Option<&Tracklet> {
        self.nights
            .get(&id.night)
            .and_then(|n| n.tracklets.get(id.index as usize))
            .or_else(|| self.kept_aside.get(&id))
    }

    /// The link state of the tracklet `id`, when it is in the window.
    pub fn state(&self, id: TrackletId) -> Option<&LinkState> {
        self.nights
            .get(&id.night)
            .and_then(|n| n.states.get(id.index as usize))
    }

    fn state_mut(&mut self, id: TrackletId) -> Option<&mut LinkState> {
        self.nights
            .get_mut(&id.night)
            .and_then(|n| n.states.get_mut(id.index as usize))
    }

    /// Number of tracklets in the window (those kept aside excluded).
    pub fn len(&self) -> usize {
        self.nights.values().map(|n| n.tracklets.len()).sum()
    }

    /// Whether the window holds no tracklet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every tracklet held: those of the window, night by night in rank
    /// order, then those kept aside.
    pub fn all_tracklets(&self) -> impl Iterator<Item = &Tracklet> + '_ {
        self.nights
            .values()
            .flat_map(|n| n.tracklets.iter())
            .chain(self.kept_aside.values())
    }

    /// Number of tracklets kept aside.
    pub fn n_kept_aside(&self) -> usize {
        self.kept_aside.len()
    }

    /// Number of links waiting to become chains.
    pub fn n_awaiting_links(&self) -> usize {
        self.awaiting.values().map(Vec::len).sum()
    }

    /// Add the tracklets of `night`, numbered `0..` in its rank order.
    ///
    /// # Errors
    ///
    /// [`StoreError::NightNotAfterLast`] when `night` is not after the last
    /// night inserted; [`StoreError::MisnumberedTracklet`] when a tracklet
    /// is not identified by `night` and its rank.
    pub fn insert_night(
        &mut self,
        night: NightId,
        tracklets: Vec<Tracklet>,
    ) -> Result<(), StoreError> {
        if let Some(last) = self.last_night
            && night <= last
        {
            return Err(StoreError::NightNotAfterLast { night, last });
        }
        for (rank, t) in tracklets.iter().enumerate() {
            if t.id.night != night || t.id.index as usize != rank {
                return Err(StoreError::MisnumberedTracklet {
                    night,
                    rank,
                    found: t.id,
                });
            }
        }
        let night_tracklets = NightTracklets {
            states: vec![LinkState::default(); tracklets.len()],
            index: NightIndex::new(&tracklets),
            tracklets,
        };
        self.nights.insert(night, night_tracklets);
        self.last_night = Some(night);
        Ok(())
    }

    /// The seeds of the search of `target`: the tracklets of the nights from
    /// `target − max_delay` to before `target`, not consumed, oldest night
    /// first, in rank order.
    pub fn seeds(
        &self,
        target: NightId,
        max_delay: u32,
    ) -> impl Iterator<Item = (&Tracklet, &LinkState)> + '_ {
        let first = NightId(target.0.saturating_sub(max_delay));
        self.nights
            .range(first..target)
            .flat_map(|(_, n)| n.tracklets.iter().zip(&n.states))
            .filter(|(_, state)| !state.consumed)
    }

    /// Record the links found for `night`, and return the chains they
    /// complete.
    ///
    /// A link `seed → candidate` completes the chains `a → seed → candidate`
    /// for every earlier link `a → seed`, if `night` is the first night the
    /// seed is linked to. Each link is then kept until its candidate gets a
    /// link of its own.
    ///
    /// # Arguments
    ///
    /// - `night` — the night being closed: every candidate is of `night`.
    /// - `links` — the links found, in any order; a pair found by both
    ///   passes counts once, for the first pass.
    ///
    /// # Returns
    ///
    /// The chains completed, sorted.
    ///
    /// # Errors
    ///
    /// [`StoreError::InvalidLink`] when a link names a tracklet the store
    /// does not hold or that is consumed, a candidate not of `night` or a
    /// seed not before it; the store is then unchanged.
    pub fn record_links(
        &mut self,
        night: NightId,
        links: &[LinkRecord],
    ) -> Result<Vec<Chain>, StoreError> {
        for link in links {
            let valid = link.candidate.night == night
                && link.seed.night < night
                && [link.seed, link.candidate]
                    .iter()
                    .all(|&id| self.state(id).is_some_and(|s| !s.consumed));
            if !valid {
                return Err(StoreError::InvalidLink(*link));
            }
        }
        // One record per pair, the first pass first.
        let mut links = links.to_vec();
        links.sort_unstable_by_key(|l| (l.seed, l.candidate, l.pass));
        links.dedup_by_key(|l| (l.seed, l.candidate));

        let mut chains = Vec::new();
        for by_seed in links.chunk_by(|x, y| x.seed == y.seed) {
            let seed = by_seed[0].seed;
            let state = self.state_mut(seed).expect("checked above");
            let first_link = state.first_link.is_none();
            state.first_link.get_or_insert(night);
            if by_seed.iter().any(|l| l.pass == InterNightPass::First) {
                state.first_pass_link.get_or_insert(night);
            }
            if first_link && let Some(earlier) = self.awaiting.remove(&seed) {
                for &a in &earlier {
                    for link in by_seed {
                        chains.push(Chain {
                            a,
                            b: seed,
                            c: link.candidate,
                        });
                    }
                }
            }
        }
        for link in &links {
            self.state_mut(link.candidate)
                .expect("checked above")
                .linked_as_candidate = true;
            self.awaiting
                .entry(link.candidate)
                .or_default()
                .push(link.seed);
        }
        chains.sort_unstable();
        Ok(chains)
    }

    /// Mark the tracklets `ids` consumed: they started an object. They are
    /// no longer seeds nor candidates, and the links waiting on them are
    /// dropped. Unknown identifiers are ignored.
    pub fn consume(&mut self, ids: impl IntoIterator<Item = TrackletId>) {
        let ids: BTreeSet<TrackletId> = ids.into_iter().collect();
        for &id in &ids {
            if let Some(state) = self.state_mut(id) {
                state.consumed = true;
            }
            self.awaiting.remove(&id);
            self.kept_aside.remove(&id);
        }
        self.awaiting.retain(|_, seeds| {
            seeds.retain(|a| !ids.contains(a));
            !seeds.is_empty()
        });
    }

    /// Evict the nights before `oldest`.
    ///
    /// The links waiting on an evicted tracklet are dropped; an evicted
    /// tracklet that is still the first tracklet of a waiting link is kept
    /// aside until that link becomes a chain or is dropped.
    pub fn evict_before(&mut self, oldest: NightId) -> EvictionStats {
        let mut stats = EvictionStats::default();
        let kept = self.nights.split_off(&oldest);
        let evicted = std::mem::replace(&mut self.nights, kept);
        self.awaiting.retain(|b, _| b.night >= oldest);
        let referenced: BTreeSet<TrackletId> = self.awaiting.values().flatten().copied().collect();
        for (_, night) in evicted {
            for (tracklet, state) in night.tracklets.into_iter().zip(night.states) {
                stats.evicted += 1;
                if state.first_link.is_none() && !state.linked_as_candidate && !state.consumed {
                    stats.never_linked += 1;
                }
                if referenced.contains(&tracklet.id) {
                    stats.kept_aside += 1;
                    self.kept_aside.insert(tracklet.id, tracklet);
                }
            }
        }
        self.kept_aside.retain(|id, _| referenced.contains(id));
        stats
    }

    /// The store as it is written in a snapshot.
    pub fn to_snapshot(&self) -> TrackletStoreSnapshot {
        TrackletStoreSnapshot {
            nights: self
                .nights
                .iter()
                .map(|(night, n)| StoredNight {
                    night: night.0,
                    tracklets: n.tracklets.iter().map(StoredTracklet::of).collect(),
                    states: n.states.iter().map(StoredLinkState::of).collect(),
                })
                .collect(),
            awaiting: self
                .awaiting
                .iter()
                .map(|(b, seeds)| {
                    (
                        StoredId::of(*b),
                        seeds.iter().copied().map(StoredId::of).collect(),
                    )
                })
                .collect(),
            kept_aside: self.kept_aside.values().map(StoredTracklet::of).collect(),
            last_night: self.last_night.map(|n| n.0),
        }
    }

    /// The store of a snapshot; the sky indexes are rebuilt.
    ///
    /// # Errors
    ///
    /// A message when the snapshot is inconsistent: a tracklet that is not
    /// one (fewer than two detections, or one epoch), detections shared by
    /// two tracklets, misnumbered tracklets, or a link to a tracklet the
    /// snapshot does not hold.
    pub fn from_snapshot(snapshot: TrackletStoreSnapshot) -> Result<Self, String> {
        // Every detection of the store, in one dataset, to make them
        // `Observation`s again.
        let all = snapshot
            .nights
            .iter()
            .flat_map(|n| &n.tracklets)
            .chain(&snapshot.kept_aside);
        let inputs: Vec<ObservationInput> = all
            .flat_map(|t| &t.detections)
            .map(StoredDetection::to_input)
            .collect();
        let (dataset, indices) = ObsDataset::empty()
            .push_observation(inputs)
            .map_err(|e| format!("tracklet detections: {e}"))?;
        let mut next = indices.into_iter();
        let mut rebuild = |stored: &StoredTracklet| -> Result<Tracklet, String> {
            let detections = (0..stored.detections.len())
                .map(|_| {
                    let index = next.next().expect("one index per detection");
                    dataset
                        .get_obs_by_index(index)
                        .cloned()
                        .expect("index of the dataset")
                })
                .collect();
            let id = stored.id.to_id();
            let pass = match stored.pass {
                0 => IntraNightPass::First,
                _ => IntraNightPass::Second,
            };
            Tracklet::new(id, detections, pass, stored.first_link_llr)
                .ok_or_else(|| format!("tracklet {id:?} has fewer than two epochs"))
        };

        let mut store = Self {
            last_night: snapshot.last_night.map(NightId),
            ..Self::default()
        };
        for stored_night in &snapshot.nights {
            let night = NightId(stored_night.night);
            let tracklets = stored_night
                .tracklets
                .iter()
                .map(&mut rebuild)
                .collect::<Result<Vec<_>, _>>()?;
            if stored_night.states.len() != tracklets.len() {
                return Err(format!(
                    "night {night:?}: one link state per tracklet expected"
                ));
            }
            for (rank, t) in tracklets.iter().enumerate() {
                if t.id.night != night || t.id.index as usize != rank {
                    return Err(format!(
                        "tracklet {:?} at rank {rank} of night {night:?}",
                        t.id
                    ));
                }
            }
            let states = stored_night.states.iter().map(|s| s.to_state()).collect();
            store.nights.insert(
                night,
                NightTracklets {
                    index: NightIndex::new(&tracklets),
                    tracklets,
                    states,
                },
            );
        }
        for stored in &snapshot.kept_aside {
            let t = rebuild(stored)?;
            store.kept_aside.insert(t.id, t);
        }
        for (b, seeds) in &snapshot.awaiting {
            let b = b.to_id();
            let seeds: Vec<TrackletId> = seeds.iter().map(|s| s.to_id()).collect();
            if let Some(id) = std::iter::once(b)
                .chain(seeds.iter().copied())
                .find(|&id| store.get(id).is_none())
            {
                return Err(format!(
                    "a waiting link names {id:?}, which the snapshot does not hold"
                ));
            }
            store.awaiting.insert(b, seeds);
        }
        Ok(store)
    }
}

/* ------------------------------- snapshot ------------------------------- */

/// A [`TrackletStore`] as written in the engine snapshot.
#[derive(Clone, Debug, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct TrackletStoreSnapshot {
    nights: Vec<StoredNight>,
    awaiting: Vec<(StoredId, Vec<StoredId>)>,
    kept_aside: Vec<StoredTracklet>,
    last_night: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredNight {
    night: u32,
    tracklets: Vec<StoredTracklet>,
    states: Vec<StoredLinkState>,
}

#[derive(Clone, Copy, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredId {
    night: u32,
    index: u32,
}

impl StoredId {
    fn of(id: TrackletId) -> Self {
        Self {
            night: id.night.0,
            index: id.index,
        }
    }

    fn to_id(self) -> TrackletId {
        TrackletId {
            night: NightId(self.night),
            index: self.index,
        }
    }
}

#[derive(Clone, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredTracklet {
    id: StoredId,
    detections: Vec<StoredDetection>,
    /// 0: first intra-night pass, 1: second.
    pass: u8,
    first_link_llr: Option<f64>,
}

impl StoredTracklet {
    fn of(t: &Tracklet) -> Self {
        Self {
            id: StoredId::of(t.id),
            detections: t.detections.iter().map(StoredDetection::of).collect(),
            pass: match t.pass {
                IntraNightPass::First => 0,
                IntraNightPass::Second => 1,
            },
            first_link_llr: t.first_link_llr,
        }
    }
}

/// The filter of a detection.
#[derive(Clone, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
enum StoredFilter {
    Name(String),
    Code(u32),
}

/// The observer of a detection.
#[derive(Clone, Copy, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
enum StoredObserver {
    Unknown,
    Index(u64),
    MpcCode([u8; 3]),
}

/// One detection, field by field.
#[derive(Clone, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredDetection {
    id: u64,
    ra: f64,
    ra_error: f64,
    dec: f64,
    dec_error: f64,
    magnitude: f64,
    magnitude_error: f64,
    filter: StoredFilter,
    mjd_tt: f64,
    observer: StoredObserver,
}

impl StoredDetection {
    fn of(o: &photom::observation_dataset::observation::Observation) -> Self {
        let c = o.equ_coord();
        let p = o.photometry();
        Self {
            id: *o.id(),
            ra: c.ra,
            ra_error: c.ra_error,
            dec: c.dec,
            dec_error: c.dec_error,
            magnitude: p.magnitude,
            magnitude_error: p.error,
            filter: match &p.filter {
                Filter::String(name) => StoredFilter::Name(name.clone()),
                Filter::Int(code) => StoredFilter::Code(*code),
            },
            mjd_tt: o.mjd_tt(),
            observer: match o.observer_id() {
                None => StoredObserver::Unknown,
                Some(ObserverId::IntId(i)) => StoredObserver::Index(*i as u64),
                Some(ObserverId::MpcCode(code)) => StoredObserver::MpcCode(*code),
            },
        }
    }

    fn to_input(&self) -> ObservationInput {
        ObservationInput::new(
            self.id,
            EquCoord::new(self.ra, self.ra_error, self.dec, self.dec_error),
            Photometry {
                magnitude: self.magnitude,
                error: self.magnitude_error,
                filter: match &self.filter {
                    StoredFilter::Name(name) => Filter::String(name.clone()),
                    StoredFilter::Code(code) => Filter::Int(*code),
                },
            },
            self.mjd_tt,
            match self.observer {
                StoredObserver::Unknown => None,
                StoredObserver::Index(i) => Some(ObserverId::IntId(i as usize)),
                StoredObserver::MpcCode(code) => Some(ObserverId::MpcCode(code)),
            },
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredLinkState {
    first_link: Option<u32>,
    first_pass_link: Option<u32>,
    linked_as_candidate: bool,
    consumed: bool,
}

impl StoredLinkState {
    fn of(s: &LinkState) -> Self {
        Self {
            first_link: s.first_link.map(|n| n.0),
            first_pass_link: s.first_pass_link.map(|n| n.0),
            linked_as_candidate: s.linked_as_candidate,
            consumed: s.consumed,
        }
    }

    fn to_state(self) -> LinkState {
        LinkState {
            first_link: self.first_link.map(NightId),
            first_pass_link: self.first_pass_link.map(NightId),
            linked_as_candidate: self.linked_as_candidate,
            consumed: self.consumed,
        }
    }
}

#[cfg(test)]
mod tests {
    use photom::observation_dataset::observation::Observation;
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::tracklet::test_support::dataset;

    fn id(night: u32, index: u32) -> TrackletId {
        TrackletId {
            night: NightId(night),
            index,
        }
    }

    /// `n` tracklets of `night`, 20 minutes long, at distinct places.
    fn night_tracklets(night: u32, n: u32) -> Vec<Tracklet> {
        let t0 = f64::from(night) + 0.1;
        let rows: Vec<_> = (0..n)
            .flat_map(|k| {
                let base = u64::from(night) * 1000 + 2 * u64::from(k);
                let ra = 1.0 + 0.01 * f64::from(k);
                [
                    (base, ra, 0.1, t0, 20.0),
                    (base + 1, ra + 1e-5, 0.1, t0 + 20.0 / 1440.0, 20.0),
                ]
            })
            .collect();
        let ds = dataset(&rows);
        let obs: Vec<Observation> = ds.iter_observations().cloned().collect();
        obs.chunks(2)
            .enumerate()
            .map(|(k, pair)| {
                let pass = if k % 2 == 0 {
                    IntraNightPass::First
                } else {
                    IntraNightPass::Second
                };
                let llr = (k % 3 == 0).then_some(k as f64);
                Tracklet::new(id(night, k as u32), pair.to_vec(), pass, llr).unwrap()
            })
            .collect()
    }

    fn link(seed: TrackletId, candidate: TrackletId) -> LinkRecord {
        LinkRecord {
            seed,
            candidate,
            pass: InterNightPass::First,
        }
    }

    /// A store of the nights `(night, number of tracklets)`.
    fn store(nights: &[(u32, u32)]) -> TrackletStore {
        let mut store = TrackletStore::default();
        for &(night, n) in nights {
            store
                .insert_night(NightId(night), night_tracklets(night, n))
                .unwrap();
        }
        store
    }

    #[test]
    fn chains_follow_the_first_linked_night() {
        // A(1) → B(2); B(2) → C(4), C'(4), D(6); A(1) → C(4).
        let (a, b, c, c2, d) = (id(1, 0), id(2, 0), id(4, 0), id(4, 1), id(6, 0));
        let mut store = store(&[(1, 1), (2, 1)]);
        assert_eq!(
            store.record_links(NightId(2), &[link(a, b)]).unwrap(),
            vec![]
        );
        store
            .insert_night(NightId(4), night_tracklets(4, 2))
            .unwrap();
        let chains = store
            .record_links(NightId(4), &[link(b, c), link(b, c2), link(a, c)])
            .unwrap();
        assert_eq!(chains, vec![Chain { a, b, c }, Chain { a, b, c: c2 }]);
        store
            .insert_night(NightId(6), night_tracklets(6, 1))
            .unwrap();
        assert_eq!(
            store.record_links(NightId(6), &[link(b, d)]).unwrap(),
            vec![]
        );
        assert_eq!(store.state(b).unwrap().first_link, Some(NightId(4)));
        assert!(store.state(c).unwrap().linked_as_candidate);
    }

    #[test]
    fn first_pass_link_ignores_the_second_pass() {
        let mut store = store(&[(1, 1), (2, 1)]);
        let second = LinkRecord {
            pass: InterNightPass::Second,
            ..link(id(1, 0), id(2, 0))
        };
        store.record_links(NightId(2), &[second]).unwrap();
        let state = store.state(id(1, 0)).unwrap();
        assert_eq!(state.first_link, Some(NightId(2)));
        assert_eq!(state.first_pass_link, None);
    }

    #[test]
    fn invalid_inputs_are_refused_and_change_nothing() {
        let mut s = store(&[(1, 1), (2, 1)]);
        assert_eq!(
            s.insert_night(NightId(2), vec![]),
            Err(StoreError::NightNotAfterLast {
                night: NightId(2),
                last: NightId(2)
            })
        );
        assert!(matches!(
            s.insert_night(NightId(3), night_tracklets(4, 1)),
            Err(StoreError::MisnumberedTracklet { .. })
        ));
        let bad = [link(id(1, 0), id(2, 0)), link(id(1, 5), id(2, 0))];
        assert!(matches!(
            s.record_links(NightId(2), &bad),
            Err(StoreError::InvalidLink(_))
        ));
        assert_eq!(s.n_awaiting_links(), 0);
        assert_eq!(*s.state(id(1, 0)).unwrap(), LinkState::default());
    }

    #[test]
    fn consumed_tracklets_are_neither_seeds_nor_chain_ends() {
        let (a, b, c) = (id(1, 0), id(2, 0), id(3, 0));
        let mut s = store(&[(1, 2), (2, 1)]);
        s.record_links(NightId(2), &[link(a, b)]).unwrap();
        s.consume([a]);
        assert_eq!(s.n_awaiting_links(), 0);
        let seeds: Vec<TrackletId> = s.seeds(NightId(3), 15).map(|(t, _)| t.id).collect();
        assert_eq!(seeds, vec![id(1, 1), b]);
        s.insert_night(NightId(3), night_tracklets(3, 1)).unwrap();
        assert_eq!(s.record_links(NightId(3), &[link(b, c)]).unwrap(), vec![]);
        assert!(s.record_links(NightId(3), &[link(a, c)]).is_err());
    }

    #[test]
    fn an_evicted_first_tracklet_is_kept_aside_until_its_chain() {
        let (a, b, c) = (id(1, 0), id(10, 0), id(20, 0));
        let mut s = store(&[(1, 2), (10, 1)]);
        s.record_links(NightId(10), &[link(a, b)]).unwrap();
        let stats = s.evict_before(NightId(5));
        assert_eq!(
            stats,
            EvictionStats {
                evicted: 2,
                never_linked: 1,
                kept_aside: 1
            }
        );
        assert_eq!(s.nights().collect::<Vec<_>>(), vec![NightId(10)]);
        assert!(s.get(a).is_some() && s.state(a).is_none());
        s.insert_night(NightId(20), night_tracklets(20, 1)).unwrap();
        assert_eq!(
            s.record_links(NightId(20), &[link(b, c)]).unwrap(),
            vec![Chain { a, b, c }]
        );
        s.evict_before(NightId(6));
        assert_eq!(s.n_kept_aside(), 0);
    }

    #[test]
    fn a_snapshot_round_trips() {
        let mut s = store(&[(1, 3), (2, 2)]);
        s.record_links(
            NightId(2),
            &[link(id(1, 0), id(2, 0)), link(id(1, 2), id(2, 1))],
        )
        .unwrap();
        s.consume([id(1, 1)]);
        s.evict_before(NightId(2));
        let snapshot = s.to_snapshot();
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&snapshot).unwrap();
        let decoded =
            rkyv::from_bytes::<TrackletStoreSnapshot, rkyv::rancor::Error>(&bytes).unwrap();
        let restored = TrackletStore::from_snapshot(decoded).unwrap();
        assert_eq!(restored.to_snapshot(), snapshot);
        assert_eq!(restored.index(NightId(2)), s.index(NightId(2)));
        assert_eq!(
            restored.get(id(2, 1)).unwrap().kinematics,
            s.get(id(2, 1)).unwrap().kinematics
        );
    }

    #[test]
    fn an_inconsistent_snapshot_is_refused() {
        let mut snapshot = store(&[(1, 1)]).to_snapshot();
        snapshot.nights[0].tracklets[0].detections.pop();
        assert!(TrackletStore::from_snapshot(snapshot).is_err());
        let mut snapshot = store(&[(1, 1)]).to_snapshot();
        snapshot
            .awaiting
            .push((StoredId::of(id(1, 0)), vec![StoredId::of(id(0, 3))]));
        assert!(TrackletStore::from_snapshot(snapshot).is_err());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Over random nights, links, consumptions and evictions with a
        /// window of `window` nights: consumed tracklets are never seeds,
        /// no night older than the window stays, every waiting link resolves,
        /// nothing is kept aside without a waiting link, chains are made of
        /// links, and the snapshot round-trips.
        #[test]
        fn prop_store_invariants(
            gaps in prop::collection::vec(1u32..4, 1..14),
            sizes in prop::collection::vec(0u32..4, 14),
            seed in any::<u64>(),
            window in 2u32..6,
        ) {
            let mut state = seed | 1;
            let mut random = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut store = TrackletStore::default();
            let mut all_links = BTreeSet::new();
            let mut night = 100u32;
            for (gap, &size) in gaps.iter().zip(&sizes) {
                night += gap;
                let n = NightId(night);
                store.insert_night(n, night_tracklets(night, size)).unwrap();
                let seeds: Vec<TrackletId> = store.seeds(n, window).map(|(t, _)| t.id).collect();
                for (t, s) in store.seeds(n, window) {
                    prop_assert!(!s.consumed && t.id.night < n && t.id.night.0 >= night - window);
                }
                let mut links = Vec::new();
                for &s in &seeds {
                    for c in 0..size {
                        if random() % 3 == 0 {
                            let pass = if random() % 2 == 0 { InterNightPass::First } else { InterNightPass::Second };
                            links.push(LinkRecord { seed: s, candidate: id(night, c), pass });
                        }
                    }
                }
                all_links.extend(links.iter().map(|l| (l.seed, l.candidate)));
                let chains = store.record_links(n, &links).unwrap();
                for chain in &chains {
                    prop_assert!(all_links.contains(&(chain.a, chain.b)));
                    prop_assert!(all_links.contains(&(chain.b, chain.c)));
                    prop_assert_eq!(chain.c.night, n);
                }
                if let Some(chain) = chains.first() {
                    store.consume(chain.tracklets());
                }
                store.evict_before(NightId(night + 1 - window));
                prop_assert!(store.nights().all(|m| m.0 > night - window));
                for (b, seeds) in &store.awaiting {
                    prop_assert!(store.state(*b).is_some_and(|s| !s.consumed && s.first_link.is_none()));
                    for a in seeds {
                        prop_assert!(store.get(*a).is_some());
                    }
                }
                let referenced: BTreeSet<TrackletId> = store.awaiting.values().flatten().copied().collect();
                prop_assert!(store.kept_aside.keys().all(|k| referenced.contains(k)));
                let snapshot = store.to_snapshot();
                prop_assert_eq!(TrackletStore::from_snapshot(snapshot.clone()).unwrap().to_snapshot(), snapshot);
            }
        }
    }
}
