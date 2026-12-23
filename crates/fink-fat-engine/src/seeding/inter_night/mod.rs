//! Inter-night search: link a tracklet of an earlier night (the seed) to the
//! tracklets of the night being closed that one two-body orbit explains.
//!
//! When night `N` is closed, every tracklet of the window `N − 15 … N − 1`
//! not yet consumed is a seed ([`crate::seeding::store::TrackletStore::seeds`]).
//! Each seed is searched alone (in parallel), in two passes:
//!
//! - the **first pass** searches the distances where most objects are, 1–5
//!   and 5–100 au, by the disk;
//! - the **second pass** searches the near distances, 0.05–1 au, by the
//!   tube, for the seeds the first pass has not linked yet (on an earlier
//!   night or on `N`): it is causal. Past a short delay, it keeps only the
//!   seeds whose admissible region ends near (`rho_max_below`).
//!
//! For each band of a pass, a seed's search has three stages: the
//! candidates whose first detection may be in the band's image ([`disk`] or
//! [`tube`]), the band's closest approach to that detection ([`corridor`]),
//! and the χ of the best orbit through the four ends ([`fit`]). A
//! candidate keeps the band where it fits best, and is linked if that fit
//! passes. Nothing is cached between nights but the [`NightIndex`] of each
//! night, built when it enters the store.
//!
//! - [`config`] — [`InterNightConfig`].
//! - [`seed_model`] — the orbits of a seed over its admissible region.
//! - [`night_index`] — the sky index of one night's tracklets.
//! - [`disk`], [`tube`] — the candidate selection.
//! - [`corridor`] — the closest approach of a band to a detection.
//! - [`fit`] — the two-body fit through four detections.
//! - [`link`] — the links and the counts.

pub mod config;
pub mod corridor;
pub mod disk;
pub mod fit;
pub mod link;
pub mod night_index;
mod search;
pub mod seed_model;
pub mod tube;

use fink_fat_orbit::{ObserverGeometry, ObserverState, OrbitError};
use photom::NightId;
use rayon::prelude::*;

use self::search::{Seed, Target, search_seed};
pub use self::{
    config::{DistanceBand, InterNightConfig, PassConfig, SecondPassConfig},
    link::{InterNightOutput, InterNightStats, Link, PassStats, TubeStats},
    night_index::NightIndex,
};
use crate::{
    engine_config::{
        Validate,
        error::{FieldError, ValidationErrors},
    },
    seeding::{
        store::TrackletStore,
        tracklet::{Tracklet, TrackletId},
    },
};

/// Why the inter-night search cannot be built or run.
#[derive(Debug, thiserror::Error)]
pub enum InterNightError {
    /// The configuration is invalid.
    #[error("inter-night {0}")]
    InvalidConfig(ValidationErrors),
    /// The night searched is not in the store.
    #[error("night {} is not in the seeding store", .0.0)]
    UnknownNight(NightId),
    /// The observer's state at a detection of a tracklet is unknown: the
    /// observer geometry lacks that tracklet's night.
    #[error("no observer state for tracklet {tracklet:?}: {source}")]
    ObserverState {
        /// The tracklet.
        tracklet: TrackletId,
        /// Why the state is unknown.
        source: Box<OrbitError>,
    },
}

/// The inter-night search: a validated configuration.
///
/// Read-only once built: one search serves every night, from any thread.
#[derive(Clone, Debug)]
pub struct InterNightSearch {
    config: InterNightConfig,
    min_span: f64,
}

impl InterNightSearch {
    /// A search of the configuration `config`.
    ///
    /// # Arguments
    ///
    /// - `config` — the configuration.
    /// - `min_span` — the shortest span of a tracklet, days (the intra-night
    ///   `min_span`): the tube's bound on the noise of a candidate's rate.
    ///
    /// # Errors
    ///
    /// [`InterNightError::InvalidConfig`] when `config` does not validate or
    /// `min_span` is not positive.
    pub fn new(config: InterNightConfig, min_span: f64) -> Result<Self, InterNightError> {
        let mut errors = config.validate().err().unwrap_or_default();
        if !(min_span.is_finite() && min_span > 0.0) {
            errors.push(
                FieldError::new(
                    "min_span",
                    format!("must be finite and strictly positive, got {min_span}"),
                )
                .with_hint("set the intra-night min_span to a positive duration, e.g. \"10 min\""),
            );
        }
        if !errors.is_empty() {
            return Err(InterNightError::InvalidConfig(ValidationErrors(errors)));
        }
        Ok(Self { config, min_span })
    }

    /// The configuration.
    pub fn config(&self) -> &InterNightConfig {
        &self.config
    }

    /// Search the tracklets of `night` for the seeds of the window.
    ///
    /// Pure: the store is read, not changed; the caller records the links
    /// ([`TrackletStore::record_links`] with [`InterNightOutput::records`]).
    ///
    /// # Arguments
    ///
    /// - `store` — the window; `night` must be in it, with its seeds.
    /// - `night` — the night being closed.
    /// - `geometry` — observer states of every detection of the window.
    ///
    /// # Returns
    ///
    /// The links, sorted by seed then candidate, and the counts. The result
    /// does not depend on the number of threads.
    ///
    /// # Errors
    ///
    /// - [`InterNightError::UnknownNight`] when `night` is not in `store`;
    /// - [`InterNightError::ObserverState`] when `geometry` lacks the state
    ///   of a tracklet's first or last detection.
    pub fn search_night(
        &self,
        store: &TrackletStore,
        night: NightId,
        geometry: &ObserverGeometry,
    ) -> Result<InterNightOutput, InterNightError> {
        let index = store
            .index(night)
            .ok_or(InterNightError::UnknownNight(night))?;
        let tracklets = store.tracklets(night);
        let Some(reference) = index.reference() else {
            return Ok(InterNightOutput::default());
        };
        let ends: Vec<(ObserverState, ObserverState)> = tracklets
            .par_iter()
            .map(|t| observer_ends(t, geometry))
            .collect::<Result<_, _>>()?;
        let target = Target {
            night,
            tracklets,
            index,
            observer_ref: ends[reference as usize].0,
            ends,
        };
        let seeds: Vec<Seed<'_>> = store
            .seeds(night, self.config.window())
            .map(|(tracklet, state)| {
                Ok(Seed {
                    tracklet,
                    state,
                    ends: observer_ends(tracklet, geometry)?,
                })
            })
            .collect::<Result<_, InterNightError>>()?;
        let per_seed: Vec<(Vec<Link>, InterNightStats)> = seeds
            .par_iter()
            .map(|seed| search_seed(seed, &target, &self.config, self.min_span))
            .collect();
        let mut output = InterNightOutput::default();
        for (links, stats) in per_seed {
            output.links.extend(links);
            output.stats += stats;
        }
        output.links.sort_by_key(|l| (l.seed, l.candidate, l.pass));
        Ok(output)
    }
}

/// Observer states at the first and last detections of `tracklet`.
fn observer_ends(
    tracklet: &Tracklet,
    geometry: &ObserverGeometry,
) -> Result<(ObserverState, ObserverState), InterNightError> {
    let state = |k: usize| {
        geometry
            .state(&tracklet.detections[k])
            .map_err(|source| InterNightError::ObserverState {
                tracklet: tracklet.id,
                source: Box::new(source),
            })
    };
    Ok((state(0)?, state(tracklet.detections.len() - 1)?))
}
