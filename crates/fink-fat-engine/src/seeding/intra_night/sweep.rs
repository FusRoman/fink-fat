//! One pass of the intra-night linking: a chronological sweep, one exposure
//! at a time.
//!
//! The detections are visited in time order and grouped into exposures (equal
//! epochs). A pool of tracks is kept, indexed by the HEALPix cell of their
//! last detection ([`ActiveTracks`]). For each detection of an exposure, the
//! candidate tracks are those of the neighbouring cells, within the pass's
//! `max_dt` of their last detection, that the gates accept
//! ([`super::gates::evaluate`]). The links of the whole exposure are then
//! chosen together ([`Matcher`]): every track takes at most one detection of
//! an exposure. A detection without a link starts a new track.

use ahash::{AHashMap, AHashSet};
use photom::observation_dataset::observation::Observation;

use crate::{
    seeding::intra_night::{
        assignment,
        config::{IntraNightConfig, LinkCost, Matcher, PassConfig},
        gates::{self, MatchScore},
        prior::Population,
        track_fit::TrackFit,
    },
    spacetime_bucket::{
        healpix_binner::HealpixBinner,
        spatial_binner::{SpatialBinner, SpatialKey},
    },
};

/// Gain of any link over no link, with [`LinkCost::Gates`] and
/// [`Matcher::Assign`]: above every [`MatchScore::cost`], so that the
/// assignment first makes as many links as it can, then picks the best.
const LINK_BONUS: f64 = 1e5;

/// What one pass needs besides the detections.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pass<'a> {
    /// The settings shared by both passes.
    pub(crate) config: &'a IntraNightConfig,
    /// The gates and cost of this pass.
    pub(crate) pass: PassConfig,
    /// The population that scores the links' likelihood, when there is a
    /// prior.
    pub(crate) population: Option<&'a Population>,
}

/// A track built by a pass.
#[derive(Clone, Debug)]
pub(crate) struct Track {
    /// Its detections, as indices into the swept slice, in time order.
    pub(crate) members: Vec<usize>,
    /// Its motion fit.
    fit: TrackFit,
    /// HEALPix cell of its last detection.
    last_cell: SpatialKey,
    /// Log-likelihood ratio of its first link; `NaN` without a population,
    /// or for a track of one detection.
    pub(crate) first_link_llr: f64,
}

/// The tracks of a pass, indexed by the cell of their last detection.
#[derive(Default)]
struct ActiveTracks {
    /// Every track, active or not; its index is its identifier.
    tracks: Vec<Track>,
    /// Cell → the active tracks whose last detection is in it.
    cell_index: AHashMap<SpatialKey, Vec<usize>>,
}

impl ActiveTracks {
    /// A new track of the detection `member`.
    fn start(&mut self, member: usize, observation: &Observation, cell: SpatialKey) {
        let id = self.tracks.len();
        self.tracks.push(Track {
            members: vec![member],
            fit: TrackFit::new(observation),
            last_cell: cell,
            first_link_llr: f64::NAN,
        });
        self.cell_index.entry(cell).or_default().push(id);
    }

    /// Track `id` extended by the detection `member`, linked with the
    /// log-likelihood ratio `llr`.
    fn extend(
        &mut self,
        id: usize,
        member: usize,
        observation: &Observation,
        cell: SpatialKey,
        llr: f64,
    ) {
        let old_cell = self.tracks[id].last_cell;
        if let Some(ids) = self.cell_index.get_mut(&old_cell) {
            ids.retain(|&x| x != id);
        }
        let track = &mut self.tracks[id];
        if track.members.len() == 1 {
            track.first_link_llr = llr;
        }
        track.members.push(member);
        track.fit.push(observation);
        track.last_cell = cell;
        self.cell_index.entry(cell).or_default().push(id);
    }

    /// The tracks of `cells` whose last detection is within `max_dt` of
    /// `epoch`, appended to `out`. Older tracks leave the index for good:
    /// the sweep is chronological, they can no longer be extended.
    fn candidates_near(
        &mut self,
        cells: &[SpatialKey],
        epoch: f64,
        max_dt: f64,
        out: &mut Vec<usize>,
    ) {
        for cell in cells {
            let Some(ids) = self.cell_index.get_mut(cell) else {
                continue;
            };
            let mut k = 0;
            while k < ids.len() {
                let id = ids[k];
                if epoch - self.tracks[id].fit.last_epoch() <= max_dt {
                    out.push(id);
                    k += 1;
                } else {
                    ids.swap_remove(k);
                }
            }
        }
    }
}

/// One link the gates accept.
#[derive(Clone, Copy, Debug)]
struct Edge {
    /// The track.
    track: usize,
    /// How well the detection fits it.
    score: MatchScore,
    /// The link's log-likelihood ratio; `NaN` without a population.
    llr: f64,
}

/// Sweep the detections `order` (indices into `observations`, in time
/// order) in one pass.
///
/// # Returns
///
/// Every track, those of one detection included, in order of creation.
pub(crate) fn sweep(observations: &[&Observation], order: &[usize], pass: &Pass) -> Vec<Track> {
    let config = pass.config;
    let binner = HealpixBinner::new(config.healpix_depth);
    let search_radius = pass.pass.separation_cap() + binner.cell_radius();
    let mut active = ActiveTracks::default();
    let mut near: Vec<SpatialKey> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();

    for exposure in order.chunk_by(|&a, &b| observations[a].mjd_tt() == observations[b].mjd_tt()) {
        let density = exposure.len() as f64 / config.field_of_view_deg2;
        let cells: Vec<SpatialKey> = exposure
            .iter()
            .map(|&i| binner.key_for(observations[i].equ_coord()))
            .collect();
        let edges: Vec<Vec<Edge>> = exposure
            .iter()
            .zip(&cells)
            .map(|(&i, &cell)| {
                let observation = observations[i];
                binner.neighbors_into(cell, search_radius, &mut near);
                candidates.clear();
                active.candidates_near(
                    &near,
                    observation.mjd_tt(),
                    pass.pass.max_dt,
                    &mut candidates,
                );
                candidates
                    .iter()
                    .filter_map(|&track| {
                        let fit = &active.tracks[track].fit;
                        let score = gates::evaluate(fit, observation, config, &pass.pass)?;
                        let dmag = observation.photometry().magnitude - fit.last_magnitude();
                        let llr = pass.population.map_or(f64::NAN, |p| match score {
                            MatchScore::FirstLink { dt, separation } => {
                                p.first_link(separation, dt, dmag, density)
                            }
                            MatchScore::Fitted {
                                residual, variance, ..
                            } => p.fitted_link(residual, variance, dmag, density),
                        });
                        let acceptable = match pass.pass.cost {
                            LinkCost::Gates => true,
                            LinkCost::Llr => llr > pass.pass.min_llr,
                        };
                        acceptable.then_some(Edge { track, score, llr })
                    })
                    .collect()
            })
            .collect();
        let chosen = match config.matcher {
            Matcher::Greedy => greedy(&edges, pass),
            Matcher::Assign => assign(&edges, pass),
        };
        for ((&i, &cell), link) in exposure.iter().zip(&cells).zip(chosen) {
            match link {
                Some(edge) => active.extend(edge.track, i, observations[i], cell, edge.llr),
                None => active.start(i, observations[i], cell),
            }
        }
    }
    active.tracks
}

/// One detection at a time, in exposure order, each taking its best track
/// among those still free.
fn greedy<'a>(edges: &'a [Vec<Edge>], pass: &Pass) -> Vec<Option<&'a Edge>> {
    let mut taken = AHashSet::new();
    edges
        .iter()
        .map(|options| {
            let mut best: Option<&Edge> = None;
            for edge in options.iter().filter(|e| !taken.contains(&e.track)) {
                let better = best.is_none_or(|b| match pass.pass.cost {
                    LinkCost::Gates => edge
                        .score
                        .is_better_than(b.score, pass.config.fallback_rank),
                    LinkCost::Llr => edge.llr > b.llr,
                });
                if better {
                    best = Some(edge);
                }
            }
            if let Some(b) = best {
                taken.insert(b.track);
            }
            best
        })
        .collect()
}

/// The links of the exposure of best total gain, by linear assignment.
fn assign<'a>(edges: &'a [Vec<Edge>], pass: &Pass) -> Vec<Option<&'a Edge>> {
    let mut column_of_track: AHashMap<usize, usize> = AHashMap::new();
    let rows: Vec<Vec<(usize, f64)>> = edges
        .iter()
        .map(|options| {
            options
                .iter()
                .map(|edge| {
                    let next = column_of_track.len();
                    let gain = match pass.pass.cost {
                        LinkCost::Gates => {
                            LINK_BONUS - edge.score.cost(pass.config.residual_sigma, &pass.pass)
                        }
                        LinkCost::Llr => edge.llr - pass.pass.min_llr,
                    };
                    (*column_of_track.entry(edge.track).or_insert(next), gain)
                })
                .collect()
        })
        .collect();
    let solution = assignment::solve(&rows, column_of_track.len());
    edges
        .iter()
        .zip(solution)
        .map(|(options, column)| {
            column.and_then(|c| options.iter().find(|e| column_of_track[&e.track] == c))
        })
        .collect()
}
