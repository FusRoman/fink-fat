//! What the inter-night search returns: the links, and the counts of the
//! work done.

use std::ops::AddAssign;

use crate::seeding::{
    store::{InterNightPass, LinkRecord},
    tracklet::TrackletId,
};

/// A seed linked to a tracklet of the night searched: one two-body orbit
/// fits the seed's ends and the candidate's ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    /// The tracklet of an earlier night.
    pub seed: TrackletId,
    /// The tracklet of the night searched.
    pub candidate: TrackletId,
    /// The pass that found it.
    pub pass: InterNightPass,
    /// Rank, in its pass's bands, of the band where the candidate fits best.
    pub band: usize,
    /// Closest approach of that band's orbits to the candidate's first
    /// detection, rad.
    pub miss: f64,
    /// Normalized χ of the fit in that band.
    pub chi: f64,
}

impl Link {
    /// The link as the store records it.
    pub fn record(&self) -> LinkRecord {
        LinkRecord {
            seed: self.seed,
            candidate: self.candidate,
            pass: self.pass,
        }
    }
}

/// Counts of one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassStats {
    /// Seeds searched.
    pub seeds: u64,
    /// `(seed, band)` searches with at least one bound orbit.
    pub seed_bands: u64,
    /// `(seed, band, candidate)` triples selected by the disk or the tube.
    pub candidates: u64,
    /// Those whose first detection is in the corridor.
    pub corridor: u64,
    /// Levenberg–Marquardt fits run.
    pub fits: u64,
    /// Levenberg–Marquardt iterations.
    pub fit_iterations: u64,
    /// Links found.
    pub links: u64,
}

impl AddAssign for PassStats {
    fn add_assign(&mut self, o: Self) {
        self.seeds += o.seeds;
        self.seed_bands += o.seed_bands;
        self.candidates += o.candidates;
        self.corridor += o.corridor;
        self.fits += o.fits;
        self.fit_iterations += o.fit_iterations;
        self.links += o.links;
    }
}

/// Counts of the tube queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TubeStats {
    /// Queries.
    pub queries: u64,
    /// Leaves of the tilings kept.
    pub leaves: u64,
    /// Tilings started again with coarser leaves.
    pub retries: u64,
    /// Queries given up for the disk: the image covered too much sky.
    pub disk_fallbacks: u64,
}

impl AddAssign for TubeStats {
    fn add_assign(&mut self, o: Self) {
        self.queries += o.queries;
        self.leaves += o.leaves;
        self.retries += o.retries;
        self.disk_fallbacks += o.disk_fallbacks;
    }
}

/// Counts of one night's search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterNightStats {
    /// Seeds in the window.
    pub seeds: u64,
    /// The first pass.
    pub first_pass: PassStats,
    /// The second pass.
    pub second_pass: PassStats,
    /// Seeds left out of the second pass past its short delay, their
    /// admissible region reaching beyond `rho_max_below`.
    pub second_pass_far_seeds: u64,
    /// The tube queries.
    pub tube: TubeStats,
}

impl AddAssign for InterNightStats {
    fn add_assign(&mut self, o: Self) {
        self.seeds += o.seeds;
        self.first_pass += o.first_pass;
        self.second_pass += o.second_pass;
        self.second_pass_far_seeds += o.second_pass_far_seeds;
        self.tube += o.tube;
    }
}

/// The links of one night and the counts of their search.
#[derive(Clone, Debug, Default)]
pub struct InterNightOutput {
    /// The links, sorted by seed, then candidate.
    pub links: Vec<Link>,
    /// Counts.
    pub stats: InterNightStats,
}

impl InterNightOutput {
    /// The links as the store records them.
    pub fn records(&self) -> Vec<LinkRecord> {
        self.links.iter().map(Link::record).collect()
    }
}
