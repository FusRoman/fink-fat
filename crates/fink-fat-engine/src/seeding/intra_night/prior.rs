//! Link likelihood: one real object against a chance neighbour.
//!
//! When a detection `d` of an exposure could extend a track `T`, two
//! hypotheses compete: `d` is the next detection of the object of `T`
//! (H₁), or an unrelated detection that happens to fall there, uniformly
//! with the density `ρ` (per deg²) of the exposure's detections (H₀). The
//! log-likelihood ratio of the link is
//!
//! $$\mathrm{LLR} = \ln p(\text{position} \mid H_1) - \ln \rho
//!   + \ln \frac{p_\text{same}(|\Delta m|)}{p_\text{chance}(|\Delta m|)}.$$
//!
//! - **Track of one detection** ([`Population::first_link`]): the velocity
//!   is unknown, so `p(position) = f(v) / Δt²`, with `f` the density of the
//!   apparent velocity vector per (deg/day)², isotropic, from a histogram of
//!   the speed (110 logarithmic bins from 10⁻⁴ deg/day, 0.05 dex wide). A
//!   share [`UNIFORM_SHARE`] of the density is spread uniformly over the disc
//!   of the largest speed, so that no velocity is impossible.
//! - **Fitted track** ([`Population::fitted_link`]): `p(position)` is the
//!   Gaussian of the extrapolation residual; nothing to calibrate.
//! - `p_same(|Δm|)` is the histogram of the magnitude difference of two
//!   detections of one object in a night (60 bins of 0.1 mag);
//!   `p_chance(|Δm|)` that of two detections drawn at random, from the
//!   histogram of every magnitude. Both are smoothed by half a count per bin.
//!
//! A positive ratio means "same object" is the likelier hypothesis.
//!
//! # Populations
//!
//! A [`LinkPrior`] holds two [`Population`]s: every object (`all`, for the
//! first pass) and the objects faster than the first pass allows (`fast`,
//! for the second pass, which only sees fast movers).
//!
//! # Calibration
//!
//! `f(v)` and `p_same` need a truth: [`PriorCalibration`] accumulates the
//! first pair of detections of every true object of a simulation, and the
//! magnitude of every detection, then [`PriorCalibration::finish`] turns the
//! counts into tables. It is pure: the caller chooses the nights and the
//! objects (the prototype used the even nights of the simulation, keeping
//! the odd ones as a test).

use photom::observation_dataset::observation::Observation;

use crate::seeding::{intra_night::config::IntraNightConfig, sky::ARCMIN};

/// Radians to degrees.
const DEG: f64 = 180.0 / std::f64::consts::PI;

/// log₁₀ of the lower edge of the first speed bin, in deg/day.
const SPEED_LOG10_MIN: f64 = -4.0;
/// Width of a speed bin, in dex.
const SPEED_LOG10_STEP: f64 = 0.05;
/// Number of speed bins: 10⁻⁴ to about 30 deg/day.
pub const N_SPEED_BINS: usize = 110;
/// Share of the velocity density spread uniformly over the disc of the
/// largest speed.
pub const UNIFORM_SHARE: f64 = 1e-3;
/// Width of a magnitude-difference bin, in magnitudes.
const DMAG_STEP: f64 = 0.1;
/// Number of magnitude-difference bins; the last one takes every larger
/// difference.
pub const N_DMAG_BINS: usize = 60;
/// Number of magnitude bins of the chance term (0.1 mag wide, from 0).
const N_MAGNITUDE_BINS: usize = 400;

/// Largest speed (rad/day) at which the fast population may start: 40′/day.
pub const FAST_POPULATION_MAX_SLOW_LIMIT: f64 = 40.0 * ARCMIN;

/// Speed bin of a speed in deg/day.
fn speed_bin(speed_deg_per_day: f64) -> usize {
    let x = (speed_deg_per_day.max(1e-12).log10() - SPEED_LOG10_MIN) / SPEED_LOG10_STEP;
    (x.max(0.0) as usize).min(N_SPEED_BINS - 1)
}

/// Lower edge of speed bin `k`, in deg/day (0 for the first bin, which
/// takes every slower speed).
fn speed_edge(k: usize) -> f64 {
    if k == 0 {
        0.0
    } else {
        10f64.powf(SPEED_LOG10_MIN + SPEED_LOG10_STEP * k as f64)
    }
}

/// Bin of a magnitude difference (either sign).
fn dmag_bin(dmag: f64) -> usize {
    ((dmag.abs() / DMAG_STEP) as usize).min(N_DMAG_BINS - 1)
}

/// The likelihood tables of one population of objects.
#[derive(Clone, Debug, PartialEq)]
pub struct Population {
    /// `ln f(v)` per speed bin, `f` per (deg/day)².
    ln_velocity: Vec<f64>,
    /// `ln p_same(|Δm|) − ln p_chance(|Δm|)` per magnitude-difference bin.
    ln_dmag: Vec<f64>,
    /// Number of calibration pairs behind the tables.
    n_pairs: f64,
}

/// Why tables cannot make a [`Population`].
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PopulationError {
    /// A table has the wrong number of bins.
    #[error("the {table} table has {found} bins, expected {expected}")]
    WrongLength {
        /// Which table.
        table: &'static str,
        /// Its number of bins.
        found: usize,
        /// The number of bins of the format.
        expected: usize,
    },
    /// A table holds a value that is not finite.
    #[error("the {table} table holds a non-finite value")]
    NotFinite {
        /// Which table.
        table: &'static str,
    },
}

impl Population {
    /// A population from its tables, as [`Population::ln_velocity`] and
    /// [`Population::ln_dmag`] give them.
    ///
    /// # Errors
    ///
    /// [`PopulationError`] when a table does not have the format's number of
    /// bins or holds a non-finite value.
    pub fn from_tables(
        ln_velocity: Vec<f64>,
        ln_dmag: Vec<f64>,
        n_pairs: f64,
    ) -> Result<Self, PopulationError> {
        for (table, values, expected) in [
            ("velocity", &ln_velocity, N_SPEED_BINS),
            ("magnitude difference", &ln_dmag, N_DMAG_BINS),
        ] {
            if values.len() != expected {
                return Err(PopulationError::WrongLength {
                    table,
                    found: values.len(),
                    expected,
                });
            }
            if !values.iter().all(|x| x.is_finite()) {
                return Err(PopulationError::NotFinite { table });
            }
        }
        Ok(Self {
            ln_velocity,
            ln_dmag,
            n_pairs,
        })
    }

    /// Tables from histograms.
    ///
    /// # Arguments
    ///
    /// - `speed` — calibration pairs per speed bin.
    /// - `dmag` — calibration pairs per magnitude-difference bin.
    /// - `chance` — the chance distribution of the magnitude difference, per
    ///   bin (any normalization).
    fn from_histograms(speed: &[f64], dmag: &[f64], chance: &[f64]) -> Self {
        let pi = std::f64::consts::PI;
        let n_pairs: f64 = speed.iter().sum::<f64>().max(1.0);
        let flat = UNIFORM_SHARE / (pi * speed_edge(N_SPEED_BINS).powi(2));
        let ln_velocity = (0..N_SPEED_BINS)
            .map(|k| {
                let ring = pi * (speed_edge(k + 1).powi(2) - speed_edge(k).powi(2));
                ((1.0 - UNIFORM_SHARE) * speed[k] / n_pairs / ring + flat).ln()
            })
            .collect();
        let (n_same, n_chance) = (dmag.iter().sum::<f64>(), chance.iter().sum::<f64>());
        let smoothing = 0.5 * N_DMAG_BINS as f64;
        let ln_dmag = (0..N_DMAG_BINS)
            .map(|k| {
                let same = (dmag[k] + 0.5) / (n_same + smoothing);
                let chance = (chance[k] + 0.5) / (n_chance + smoothing);
                (same / chance).ln()
            })
            .collect();
        Self {
            ln_velocity,
            ln_dmag,
            n_pairs,
        }
    }

    /// `ln f(v)` per speed bin; `f` is per (deg/day)², the bins are those of
    /// [`Population::speed_bin_edges`].
    pub fn ln_velocity(&self) -> &[f64] {
        &self.ln_velocity
    }

    /// `ln p_same(|Δm|) − ln p_chance(|Δm|)` per bin of 0.1 mag.
    pub fn ln_dmag(&self) -> &[f64] {
        &self.ln_dmag
    }

    /// Number of calibration pairs behind the tables.
    pub fn n_pairs(&self) -> f64 {
        self.n_pairs
    }

    /// Lower edge of every speed bin, in deg/day.
    pub fn speed_bin_edges() -> Vec<f64> {
        (0..N_SPEED_BINS)
            .map(|k| 10f64.powf(SPEED_LOG10_MIN + SPEED_LOG10_STEP * k as f64))
            .collect()
    }

    /// Log-likelihood ratio of the first link of a track.
    ///
    /// # Arguments
    ///
    /// - `separation` — between the track's detection and the candidate, in
    ///   radians.
    /// - `dt` — between them, in days (positive).
    /// - `dmag` — their magnitude difference.
    /// - `density` — detections of the candidate's exposure per deg².
    pub fn first_link(&self, separation: f64, dt: f64, dmag: f64, density: f64) -> f64 {
        self.ln_velocity[speed_bin(separation * DEG / dt)] - 2.0 * dt.ln()
            + self.ln_dmag[dmag_bin(dmag)]
            - density.ln()
    }

    /// Log-likelihood ratio of a link to a fitted track.
    ///
    /// # Arguments
    ///
    /// - `residual` — distance between the candidate and the track's
    ///   extrapolation, in radians.
    /// - `variance` — of the extrapolation, summed over the two sky axes, in
    ///   rad².
    /// - `dmag` — magnitude difference with the track's last detection.
    /// - `density` — detections of the candidate's exposure per deg².
    pub fn fitted_link(&self, residual: f64, variance: f64, dmag: f64, density: f64) -> f64 {
        let variance_deg2 = variance * DEG * DEG;
        -residual * residual / variance - (std::f64::consts::PI * variance_deg2).ln()
            + self.ln_dmag[dmag_bin(dmag)]
            - density.ln()
    }
}

/// The intra-night link likelihood of every object and of the fast movers.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkPrior {
    /// Every object: scores the links of the first pass.
    pub all: Population,
    /// The objects faster than the first pass allows: scores the links of
    /// the second pass.
    pub fast: Population,
}

/// Counts from which [`PriorCalibration::finish`] makes a [`LinkPrior`].
///
/// Feed it the magnitude of every detection of the calibration nights
/// ([`PriorCalibration::add_magnitude`]) and the first two detections of
/// every true object of those nights
/// ([`PriorCalibration::add_first_pair`]); [`PriorCalibration::merge`]
/// combines the counts of nights processed apart.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorCalibration {
    /// Speed (rad/day) above which an object belongs to the fast population.
    slow_limit: f64,
    /// Pairs further apart than this (days) are ignored.
    max_dt: f64,
    /// Calibration pairs per speed bin: every object, then the fast ones.
    speed: [Vec<f64>; 2],
    /// Calibration pairs per magnitude-difference bin: every object, then
    /// the fast ones.
    dmag: [Vec<f64>; 2],
    /// Detections per magnitude bin of 0.1 mag.
    magnitudes: Vec<f64>,
}

impl PriorCalibration {
    /// Empty counts.
    ///
    /// # Arguments
    ///
    /// - `slow_limit` — speed (rad/day) above which an object belongs to the
    ///   fast population: the first pass's largest speed, at most 40′/day.
    /// - `max_dt` — the first pass's longest gap (days): pairs further apart
    ///   are ignored.
    pub fn new(slow_limit: f64, max_dt: f64) -> Self {
        Self {
            slow_limit,
            max_dt,
            speed: [vec![0.0; N_SPEED_BINS], vec![0.0; N_SPEED_BINS]],
            dmag: [vec![0.0; N_DMAG_BINS], vec![0.0; N_DMAG_BINS]],
            magnitudes: vec![0.0; N_MAGNITUDE_BINS],
        }
    }

    /// Empty counts for the linking `config`: the fast population starts at
    /// the first pass's largest speed, at most [`FAST_POPULATION_MAX_SLOW_LIMIT`],
    /// and pairs further apart than the first pass's `max_dt` are ignored.
    pub fn for_config(config: &IntraNightConfig) -> Self {
        Self::new(
            config
                .first_pass
                .max_angular_speed
                .min(FAST_POPULATION_MAX_SLOW_LIMIT),
            config.first_pass.max_dt,
        )
    }

    /// Speed (rad/day) above which an object counts in the fast population.
    pub fn slow_limit(&self) -> f64 {
        self.slow_limit
    }

    /// Longest gap (days) of a counted pair.
    pub fn max_dt(&self) -> f64 {
        self.max_dt
    }

    /// Count the magnitude of one detection, for the chance term.
    pub fn add_magnitude(&mut self, magnitude: f64) {
        let bin = ((magnitude / DMAG_STEP).max(0.0) as usize).min(N_MAGNITUDE_BINS - 1);
        self.magnitudes[bin] += 1.0;
    }

    /// Count the first two detections of one object in one night, `first`
    /// before `second`. Pairs not in time order, or further apart than
    /// `max_dt`, are ignored.
    pub fn add_first_pair(&mut self, first: &Observation, second: &Observation) {
        self.add_pair(
            second.mjd_tt() - first.mjd_tt(),
            first.equ_coord().angular_separation(second.equ_coord()),
            second.photometry().magnitude - first.photometry().magnitude,
        );
    }

    /// Count the first two detections of one object in one night from their
    /// measurements: time gap `dt` (days, second minus first), `separation`
    /// (radians) and magnitude difference `dmag`. As
    /// [`PriorCalibration::add_first_pair`], for callers without
    /// [`Observation`]s.
    pub fn add_pair(&mut self, dt: f64, separation: f64, dmag: f64) {
        if dt <= 0.0 || dt > self.max_dt {
            return;
        }
        let speed = separation / dt;
        let populations = if speed > self.slow_limit { 2 } else { 1 };
        for k in 0..populations {
            self.speed[k][speed_bin(speed * DEG)] += 1.0;
            self.dmag[k][dmag_bin(dmag)] += 1.0;
        }
    }

    /// The counts of `self` and `other` together. Both must have been made
    /// with the same `slow_limit` and `max_dt`.
    pub fn merge(mut self, other: Self) -> Self {
        fn add(a: &mut [f64], b: &[f64]) {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        }
        for k in 0..2 {
            add(&mut self.speed[k], &other.speed[k]);
            add(&mut self.dmag[k], &other.dmag[k]);
        }
        add(&mut self.magnitudes, &other.magnitudes);
        self
    }

    /// The tables of the counts.
    pub fn finish(&self) -> LinkPrior {
        let n: f64 = self.magnitudes.iter().sum::<f64>().max(1.0);
        let mut chance = vec![0.0; N_DMAG_BINS];
        for (i, a) in self.magnitudes.iter().enumerate() {
            if *a == 0.0 {
                continue;
            }
            for (j, b) in self.magnitudes.iter().enumerate() {
                chance[i.abs_diff(j).min(N_DMAG_BINS - 1)] += a / n * b;
            }
        }
        LinkPrior {
            all: Population::from_histograms(&self.speed[0], &self.dmag[0], &chance),
            fast: Population::from_histograms(&self.speed[1], &self.dmag[1], &chance),
        }
    }
}

#[cfg(test)]
mod tests {
    use photom::observation_dataset::observation::Observation;
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::tracklet::test_support::dataset;

    /// A calibration of `n` objects moving east at `speed` rad/day, pairs
    /// 20 minutes apart, magnitudes 15 to 25.
    fn calibration(speeds: &[f64]) -> PriorCalibration {
        let mut c = PriorCalibration::new(40.0 * ARCMIN, 5.0 / 24.0);
        let dt = 20.0 / 1440.0;
        for (k, &speed) in speeds.iter().enumerate() {
            let mag = 15.0 + (k % 100) as f64 * 0.1;
            let ds = dataset(&[
                (2 * k as u64, 1.0, 0.1, 60000.0, mag),
                (
                    2 * k as u64 + 1,
                    1.0 + speed * dt / 0.1f64.cos(),
                    0.1,
                    60000.0 + dt,
                    mag + 0.05,
                ),
            ]);
            let obs: Vec<&Observation> = ds.iter_observations().collect();
            c.add_magnitude(obs[0].photometry().magnitude);
            c.add_magnitude(obs[1].photometry().magnitude);
            c.add_first_pair(obs[0], obs[1]);
        }
        c
    }

    #[test]
    fn the_likeliest_speed_bin_is_the_calibrated_one() {
        let prior = calibration(&vec![10.0 * ARCMIN; 200]).finish();
        let table = prior.all.ln_velocity();
        let best = (0..N_SPEED_BINS)
            .max_by(|&a, &b| table[a].total_cmp(&table[b]))
            .unwrap();
        assert_eq!(best, speed_bin(10.0 * ARCMIN * DEG));
        // Slow objects leave the fast population empty: flat density.
        assert_eq!(prior.fast.n_pairs(), 1.0);
    }

    #[test]
    fn a_close_link_beats_a_far_one() {
        let prior = calibration(&vec![10.0 * ARCMIN; 200]).finish();
        let dt = 20.0 / 1440.0;
        let near = prior.all.first_link(10.0 * ARCMIN * dt, dt, 0.0, 100.0);
        let far = prior.all.first_link(2000.0 * ARCMIN * dt, dt, 0.0, 100.0);
        assert!(near > 0.0 && near > far);
        let fitted_near = prior.all.fitted_link(1e-7, 1e-12, 0.0, 100.0);
        let fitted_far = prior.all.fitted_link(1e-5, 1e-12, 0.0, 100.0);
        assert!(fitted_near > fitted_far);
    }

    #[test]
    fn tables_of_the_wrong_length_are_refused() {
        let err = Population::from_tables(vec![0.0; 3], vec![0.0; N_DMAG_BINS], 1.0);
        assert!(matches!(
            err,
            Err(PopulationError::WrongLength { found: 3, .. })
        ));
        let err =
            Population::from_tables(vec![f64::NAN; N_SPEED_BINS], vec![0.0; N_DMAG_BINS], 1.0);
        assert!(matches!(err, Err(PopulationError::NotFinite { .. })));
    }

    proptest! {
        /// The tables are finite, the velocity density integrates to 1 over
        /// the disc of the largest speed (to the uniform share alone for a
        /// population without pairs), and they survive `from_tables`.
        #[test]
        fn prop_tables_are_finite_and_normalized(
            speeds in prop::collection::vec(1e-6..1e-1f64, 0..60),
        ) {
            let prior = calibration(&speeds).finish();
            for population in [&prior.all, &prior.fast] {
                prop_assert!(population.ln_velocity().iter().all(|x| x.is_finite()));
                prop_assert!(population.ln_dmag().iter().all(|x| x.is_finite()));
                let integral: f64 = (0..N_SPEED_BINS)
                    .map(|k| {
                        let ring = std::f64::consts::PI
                            * (speed_edge(k + 1).powi(2) - speed_edge(k).powi(2));
                        population.ln_velocity()[k].exp() * ring
                    })
                    .sum();
                prop_assert!(
                    (integral - 1.0).abs() < 1e-9 || (integral - UNIFORM_SHARE).abs() < 1e-12,
                    "{}",
                    integral
                );
                let copy = Population::from_tables(
                    population.ln_velocity().to_vec(),
                    population.ln_dmag().to_vec(),
                    population.n_pairs(),
                );
                prop_assert_eq!(copy.as_ref(), Ok(population));
            }
        }

        /// Merging counts made apart gives the counts made together.
        #[test]
        fn prop_merge_is_additive(
            a in prop::collection::vec(1e-6..1e-1f64, 0..20),
            b in prop::collection::vec(1e-6..1e-1f64, 0..20),
        ) {
            let together = calibration(&[a.clone(), b.clone()].concat());
            let apart = calibration(&a).merge(calibration(&b));
            prop_assert_eq!(together.speed, apart.speed);
            prop_assert_eq!(together.dmag, apart.dmag);
        }
    }
}
