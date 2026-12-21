//! Gates and ranking of one candidate link: a detection against a track.
//!
//! After a magnitude gate against the track's last detection, a link must
//! pass one of two gates:
//!
//! - **first link** (track of one detection): the apparent rate
//!   `separation / Δt` is at most the pass's `max_angular_speed`;
//! - **fitted link** (track of two detections or more): the distance `r`
//!   between the detection and the track's extrapolation, over
//!   `σ = sqrt(σ²_fit(t) + σ²_obs + σ²_model)`, is at most `residual_sigma`.
//!
//! A fitted link always ranks above a first link.

use photom::observation_dataset::observation::Observation;

use crate::seeding::intra_night::{
    config::{FallbackRank, IntraNightConfig, PassConfig},
    track_fit::{TrackFit, observation_variance},
};

/// How well a gated link fits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MatchScore {
    /// A track of one detection.
    FirstLink {
        /// Time gap, in days.
        dt: f64,
        /// Separation, in radians.
        separation: f64,
    },
    /// A fitted track.
    Fitted {
        /// `residual / σ`.
        normalized_residual: f64,
        /// Distance to the extrapolation, in radians.
        residual: f64,
        /// `σ²`, summed over the two axes, in rad².
        variance: f64,
    },
}

impl MatchScore {
    /// Whether `self` ranks above `other` under the gates' own measure.
    pub(crate) fn is_better_than(self, other: Self, rank: FallbackRank) -> bool {
        match (self, other) {
            (Self::Fitted { .. }, Self::FirstLink { .. }) => true,
            (Self::FirstLink { .. }, Self::Fitted { .. }) => false,
            (
                Self::Fitted {
                    normalized_residual: a,
                    ..
                },
                Self::Fitted {
                    normalized_residual: b,
                    ..
                },
            ) => a < b,
            (
                Self::FirstLink {
                    dt: a,
                    separation: sa,
                },
                Self::FirstLink {
                    dt: b,
                    separation: sb,
                },
            ) => match rank {
                FallbackRank::Dt => a < b,
                FallbackRank::DtSep => a < b || (a == b && sa < sb),
                FallbackRank::Sep => sa < sb,
            },
        }
    }

    /// The same order as a cost, for the assignment: a fitted link costs at
    /// most 1, a first link at least 2, by time gap first, then by
    /// separation. Matches [`FallbackRank::DtSep`].
    pub(crate) fn cost(self, residual_sigma: f64, pass: &PassConfig) -> f64 {
        match self {
            Self::Fitted {
                normalized_residual,
                ..
            } => normalized_residual / residual_sigma,
            Self::FirstLink { dt, separation } => {
                2.0 + 1e3 * dt / pass.max_dt + separation / pass.separation_cap()
            }
        }
    }
}

/// The score of linking `observation` to the track of fit `fit`, or `None`
/// when a gate refuses it.
pub(crate) fn evaluate(
    fit: &TrackFit,
    observation: &Observation,
    config: &IntraNightConfig,
    pass: &PassConfig,
) -> Option<MatchScore> {
    let epoch = observation.mjd_tt();
    let dt = epoch - fit.last_epoch();
    if dt <= 0.0 {
        return None;
    }
    if (observation.photometry().magnitude - fit.last_magnitude()).abs() > config.max_mag_difference
    {
        return None;
    }
    if fit.n_points() >= 2 {
        let residual = fit
            .predict(epoch)
            .angular_separation(observation.equ_coord());
        let variance = fit.prediction_variance(epoch)
            + observation_variance(observation.equ_coord())
            + config.model_sigma * config.model_sigma;
        let normalized_residual = residual / variance.max(f64::EPSILON).sqrt();
        (normalized_residual <= config.residual_sigma).then_some(MatchScore::Fitted {
            normalized_residual,
            residual,
            variance,
        })
    } else {
        let separation = fit
            .first_position()
            .angular_separation(observation.equ_coord());
        (separation / dt <= pass.max_angular_speed)
            .then_some(MatchScore::FirstLink { dt, separation })
    }
}

#[cfg(test)]
mod tests {
    use photom::observation_dataset::observation::Observation;

    use super::*;
    use crate::seeding::tracklet::test_support::dataset;

    #[test]
    fn gates_of_a_first_and_a_fitted_link() {
        let config = IntraNightConfig::default();
        let pass = config.first_pass;
        let dt = 10.0 / 1440.0;
        // 1e-5 rad in 10 min is about 4.9′/day: within 40′/day.
        let ds = dataset(&[
            (0, 1.0, 0.0, 60000.0, 20.0),
            (1, 1.0 + 1e-5, 0.0, 60000.0 + dt, 20.0),
            (2, 1.0 + 2e-5, 0.0, 60000.0 + 2.0 * dt, 20.0),
            (3, 1.0 + 3e-5, 0.0, 60000.0 + 2.0 * dt, 23.0),
            (4, 1.0 + 9e-5, 0.0, 60000.0 + 2.0 * dt, 20.0),
        ]);
        let obs: Vec<&Observation> = ds.iter_observations().collect();
        let mut fit = TrackFit::new(obs[0]);
        assert!(matches!(
            evaluate(&fit, obs[1], &config, &pass),
            Some(MatchScore::FirstLink { .. })
        ));
        fit.push(obs[1]);
        assert!(matches!(
            evaluate(&fit, obs[2], &config, &pass),
            Some(MatchScore::Fitted { .. })
        ));
        // Too faint a jump, then too far from the line.
        assert_eq!(evaluate(&fit, obs[3], &config, &pass), None);
        assert_eq!(evaluate(&fit, obs[4], &config, &pass), None);
        // Not later than the last detection.
        assert_eq!(evaluate(&fit, obs[1], &config, &pass), None);
    }

    #[test]
    fn fitted_beats_first_link_and_cost_agrees_with_dt_sep() {
        let pass = PassConfig::default();
        let fitted = MatchScore::Fitted {
            normalized_residual: 4.9,
            residual: 0.0,
            variance: 1.0,
        };
        let near = MatchScore::FirstLink {
            dt: 0.01,
            separation: 1e-6,
        };
        let far = MatchScore::FirstLink {
            dt: 0.01,
            separation: 2e-6,
        };
        assert!(fitted.is_better_than(near, FallbackRank::Dt));
        assert!(near.is_better_than(far, FallbackRank::DtSep));
        assert!(!near.is_better_than(far, FallbackRank::Dt));
        assert!(fitted.cost(5.0, &pass) < near.cost(5.0, &pass));
        assert!(near.cost(5.0, &pass) < far.cost(5.0, &pass));
    }
}
