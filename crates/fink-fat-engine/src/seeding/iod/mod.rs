//! Initial orbit determination of the chains, and the choice of the orbits
//! that start new objects.
//!
//! A chain `A → B → C` ([`Chain`]) is three tracklets of three nights that
//! the inter-night search linked in a row. Every detection of its three
//! tracklets goes to a Gauss fit ([`fink_fat_orbit::fit_gauss`]), after the
//! error model and the batch correction
//! ([`fink_fat_orbit::ErrorModel::prepare`]). The fit's generator is seeded
//! by the detections' identifiers: the orbit of a chain does not depend on
//! the other chains, on the threads or on the order of the fits.
//!
//! An orbit whose RMS of normalized residuals is at most
//! [`IodConfig::max_normalized_rms`] is kept; two kept chains sharing a
//! tracklet cannot both start an object: the lower RMS wins ([`select`]).

pub mod config;

use fink_fat_orbit::{
    ErrorModel, GaussFit, ObserverGeometry, ObserverState, OrbitError, fit_gauss, seed_from_ids,
};
use outfit::{Gauss, JPLEphem, OrbitalElements};
use photom::observation_dataset::observation::Observation;
use rayon::prelude::*;

pub use self::config::IodConfig;
use crate::seeding::{
    store::{Chain, TrackletStore},
    tracklet::TrackletId,
};

/// A chain with an orbit: a new object.
#[derive(Clone, Debug)]
pub struct SeedOrbit {
    /// The chain.
    pub chain: Chain,
    /// Every detection of its three tracklets, sorted by `(epoch, id)`,
    /// with their reported uncertainties.
    pub observations: Vec<Observation>,
    /// Heliocentric state of the observer at each detection, equatorial
    /// mean J2000, in the order of `observations`.
    pub observer_states: Vec<ObserverState>,
    /// The Gauss orbit.
    pub orbit: OrbitalElements,
    /// RMS of the normalized residuals of the detections against `orbit`.
    pub normalized_rms: f64,
}

/// Why the orbit determination of a night cannot run.
#[derive(Debug, thiserror::Error)]
pub enum IodError {
    /// A tracklet of a chain is not in the store.
    #[error("tracklet {0:?} of a chain is not in the seeding store")]
    UnknownTracklet(TrackletId),
    /// The observer's state at a detection of a chain is unknown.
    #[error("no observer state for a detection of tracklet {tracklet:?}: {source}")]
    ObserverState {
        /// The tracklet.
        tracklet: TrackletId,
        /// Why the state is unknown.
        source: Box<OrbitError>,
    },
}

/// Counts of one night's orbit determination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IodStats {
    /// Chains fitted.
    pub chains: u64,
    /// Chains without a Gauss orbit.
    pub no_orbit: u64,
    /// Chains whose orbit is above the RMS cut.
    pub rms_cut: u64,
    /// Kept chains sharing a tracklet with a better one.
    pub conflicts: u64,
    /// Orbits returned: new objects.
    pub orbits: u64,
}

/// What the fit of the chains needs, shared by every fit.
#[derive(Clone, Copy, Debug)]
pub struct ChainFitter<'a> {
    /// The Gauss method.
    pub gauss: &'a Gauss,
    /// The astrometric error model.
    pub error_model: &'a ErrorModel,
    /// Observer states of every detection of the store.
    pub geometry: &'a ObserverGeometry,
    /// Planetary ephemeris.
    pub jpl: &'a JPLEphem,
    /// Largest RMS of a kept orbit.
    pub max_normalized_rms: f64,
}

/// The outcome of the fit of one chain.
enum ChainFit {
    /// No Gauss orbit.
    NoOrbit,
    /// An orbit above the RMS cut.
    RmsCut,
    /// A kept orbit.
    Kept(Box<SeedOrbit>),
}

/// The outcome of the Gauss fit of an arc ([`fit_arc`]).
#[derive(Clone, Debug)]
pub enum ArcFit {
    /// No Gauss orbit.
    NoOrbit,
    /// An orbit whose RMS is above [`ChainFitter::max_normalized_rms`] (or
    /// not a number).
    RmsCut {
        /// RMS of the normalized residuals.
        normalized_rms: f64,
    },
    /// A kept orbit (boxed: the fit is much larger than the other variants).
    Kept(Box<GaussFit>),
}

/// Gauss fit of an arc of detections, as the seeding fits a chain: the
/// error model and the batch correction, a generator seeded by the
/// detections' identifiers, then the RMS cut.
///
/// # Arguments
///
/// - `observations` — the detections, sorted by `(epoch, id)`; their
///   observer states must be in `fitter.geometry`.
/// - `fitter` — the fit's settings and geometry.
///
/// # Returns
///
/// The [`ArcFit`]. It depends only on the detections, not on the order of
/// the fits nor on the threads.
pub fn fit_arc(observations: &[Observation], fitter: &ChainFitter<'_>) -> ArcFit {
    let references: Vec<&Observation> = observations.iter().collect();
    let prepared = fitter.error_model.prepare(&references);
    let prepared: Vec<&Observation> = prepared.iter().collect();
    let seed = seed_from_ids(observations.iter().map(|o| *o.id()));
    let Ok(fit) = fit_gauss(&prepared, fitter.gauss, fitter.geometry, fitter.jpl, seed) else {
        return ArcFit::NoOrbit;
    };
    if fit.normalized_rms > fitter.max_normalized_rms || fit.normalized_rms.is_nan() {
        return ArcFit::RmsCut {
            normalized_rms: fit.normalized_rms,
        };
    }
    ArcFit::Kept(Box::new(fit))
}

/// Fit every chain, then [`select`] the orbits that start objects.
///
/// # Arguments
///
/// - `chains` — the chains completed tonight, sorted.
/// - `store` — the store holding their tracklets.
/// - `fitter` — the fit's settings and geometry.
///
/// # Returns
///
/// The orbits selected, by increasing RMS, and the counts. The result does
/// not depend on the number of threads.
///
/// # Errors
///
/// [`IodError`] when a chain's tracklet or one of its observer states is
/// missing: the caller's store and geometry are out of step.
pub fn fit_chains(
    chains: &[Chain],
    store: &TrackletStore,
    fitter: &ChainFitter<'_>,
) -> Result<(Vec<SeedOrbit>, IodStats), IodError> {
    let fits: Vec<ChainFit> = chains
        .par_iter()
        .map(|chain| fit_chain(chain, store, fitter))
        .collect::<Result<_, _>>()?;
    let mut stats = IodStats {
        chains: chains.len() as u64,
        ..IodStats::default()
    };
    let mut kept = Vec::new();
    for fit in fits {
        match fit {
            ChainFit::NoOrbit => stats.no_orbit += 1,
            ChainFit::RmsCut => stats.rms_cut += 1,
            ChainFit::Kept(orbit) => kept.push(*orbit),
        }
    }
    let n_kept = kept.len();
    let selected = select(kept);
    stats.conflicts = (n_kept - selected.len()) as u64;
    stats.orbits = selected.len() as u64;
    Ok((selected, stats))
}

/// Fit one chain.
fn fit_chain(
    chain: &Chain,
    store: &TrackletStore,
    fitter: &ChainFitter<'_>,
) -> Result<ChainFit, IodError> {
    let mut observations: Vec<Observation> = Vec::new();
    let mut observer_states: Vec<ObserverState> = Vec::new();
    for id in chain.tracklets() {
        let tracklet = store.get(id).ok_or(IodError::UnknownTracklet(id))?;
        for detection in &tracklet.detections {
            let state =
                fitter
                    .geometry
                    .state(detection)
                    .map_err(|source| IodError::ObserverState {
                        tracklet: id,
                        source: Box::new(source),
                    })?;
            observations.push(detection.clone());
            observer_states.push(state);
        }
    }
    // The tracklets are of increasing nights, each sorted: so is the chain.
    Ok(match fit_arc(&observations, fitter) {
        ArcFit::NoOrbit => ChainFit::NoOrbit,
        ArcFit::RmsCut { .. } => ChainFit::RmsCut,
        ArcFit::Kept(fit) => {
            let GaussFit {
                orbit,
                normalized_rms,
            } = *fit;
            ChainFit::Kept(Box::new(SeedOrbit {
                chain: *chain,
                observations,
                observer_states,
                orbit,
                normalized_rms,
            }))
        }
    })
}

/// The orbits that start objects: by increasing RMS (then chain), each
/// kept unless one of its tracklets went to a better orbit.
pub fn select(mut orbits: Vec<SeedOrbit>) -> Vec<SeedOrbit> {
    orbits.sort_by(|a, b| {
        a.normalized_rms
            .total_cmp(&b.normalized_rms)
            .then(a.chain.cmp(&b.chain))
    });
    let mut used = std::collections::BTreeSet::new();
    orbits.retain(|orbit| {
        let tracklets = orbit.chain.tracklets();
        if tracklets.iter().any(|t| used.contains(t)) {
            return false;
        }
        used.extend(tracklets);
        true
    });
    orbits
}

#[cfg(test)]
mod tests {
    use photom::NightId;
    use proptest::prelude::*;

    use super::*;

    fn id(night: u32, index: u32) -> TrackletId {
        TrackletId {
            night: NightId(night),
            index,
        }
    }

    fn orbit(chain: Chain, rms: f64) -> SeedOrbit {
        SeedOrbit {
            chain,
            observations: Vec::new(),
            observer_states: Vec::new(),
            orbit: OrbitalElements::Equinoctial {
                elements: outfit::EquinoctialElements {
                    reference_epoch: 61_000.0,
                    semi_major_axis: 2.5,
                    eccentricity_sin_lon: 0.0,
                    eccentricity_cos_lon: 0.0,
                    tan_half_incl_sin_node: 0.0,
                    tan_half_incl_cos_node: 0.0,
                    mean_longitude: 0.0,
                },
                uncertainty: None,
                covariance: None,
            },
            normalized_rms: rms,
        }
    }

    #[test]
    fn the_lower_rms_wins_a_shared_tracklet() {
        let (a, b, c, c2, a2) = (id(1, 0), id(2, 0), id(3, 0), id(3, 1), id(1, 1));
        let selected = select(vec![
            orbit(Chain { a, b, c }, 0.5),
            orbit(Chain { a, b, c: c2 }, 0.3),
            orbit(
                Chain {
                    a: a2,
                    b: id(2, 1),
                    c,
                },
                0.4,
            ),
        ]);
        let chains: Vec<Chain> = selected.iter().map(|o| o.chain).collect();
        assert_eq!(
            chains,
            [
                Chain { a, b, c: c2 },
                Chain {
                    a: a2,
                    b: id(2, 1),
                    c
                }
            ]
        );
    }

    proptest! {
        /// The selection is exclusive, and keeps every orbit that shares no
        /// tracklet with a better one, whatever the input order.
        #[test]
        fn prop_selection_is_exclusive_and_greedy(
            raw in prop::collection::vec((0u32..3, 0u32..3, 0u32..3, 0.0..1.0f64), 0..20),
            shift in 0usize..20,
        ) {
            let orbits: Vec<SeedOrbit> = raw
                .iter()
                .map(|&(a, b, c, rms)| orbit(Chain { a: id(1, a), b: id(2, b), c: id(3, c) }, rms))
                .collect();
            let mut rotated = orbits.clone();
            rotated.rotate_left(shift.min(orbits.len()));
            let selected = select(orbits.clone());
            let again: Vec<Chain> = select(rotated).iter().map(|o| o.chain).collect();
            prop_assert_eq!(selected.iter().map(|o| o.chain).collect::<Vec<_>>(), again);
            let mut used = std::collections::BTreeSet::new();
            for o in &selected {
                for t in o.chain.tracklets() {
                    prop_assert!(used.insert(t));
                }
            }
            for o in &orbits {
                let lost = !selected.iter().any(|s| s.chain == o.chain && s.normalized_rms == o.normalized_rms);
                if lost {
                    let beaten = selected.iter().any(|s| {
                        s.normalized_rms <= o.normalized_rms
                            && s.chain.tracklets().iter().any(|t| o.chain.tracklets().contains(t))
                    });
                    prop_assert!(beaten);
                }
            }
        }
    }
}
