//! Incremental linear fit of a track's motion within one night.
//!
//! Over a night an object moves on a nearly straight line at a nearly
//! constant rate, so a track is modelled as
//!
//! $$x(t) = a_x + b_x\,(t - t_0), \qquad y(t) = a_y + b_y\,(t - t_0),$$
//!
//! with `x = wrap(α − α₀)·cos δ₀` and `y = δ − δ₀`, offsets from the first
//! detection `(α₀, δ₀, t₀)`. [`TrackFit`] keeps the running sums of the
//! least-squares normal equations, so adding a detection and predicting a
//! position are `O(1)`.

use photom::{coordinates::equatorial::EquCoord, observation_dataset::observation::Observation};

/// `angle` wrapped into `(−π, π]`.
fn wrap_angle(angle: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let wrapped = angle.rem_euclid(2.0 * pi);
    if wrapped > pi {
        wrapped - 2.0 * pi
    } else {
        wrapped
    }
}

/// Angular variance of a detection on the sky, summed over the two axes, in
/// rad²: `(σ_α cos δ)² + σ_δ²`.
pub(crate) fn observation_variance(coord: &EquCoord) -> f64 {
    let sigma_ra = coord.ra_error * coord.dec.cos();
    sigma_ra * sigma_ra + coord.dec_error * coord.dec_error
}

/// Running least-squares fit of a track's position against time.
#[derive(Clone, Debug)]
pub(crate) struct TrackFit {
    /// Epoch of the first detection, MJD (TT).
    epoch_ref: f64,
    /// Right ascension of the first detection, in radians.
    ra_ref: f64,
    /// Declination of the first detection, in radians.
    dec_ref: f64,
    /// Number of detections.
    n_points: usize,
    /// Σ t, Σ t², Σ x, Σ t·x, Σ y, Σ t·y, with `t` from `epoch_ref`.
    sum_t: f64,
    sum_t2: f64,
    sum_x: f64,
    sum_tx: f64,
    sum_y: f64,
    sum_ty: f64,
    /// Epoch of the last detection, MJD (TT).
    last_epoch: f64,
    /// Magnitude of the last detection.
    last_magnitude: f64,
    /// Mean [`observation_variance`] of the detections, in rad².
    mean_variance: f64,
}

impl TrackFit {
    /// The fit of a track of one detection.
    pub(crate) fn new(first: &Observation) -> Self {
        let coord = first.equ_coord();
        Self {
            epoch_ref: first.mjd_tt(),
            ra_ref: coord.ra,
            dec_ref: coord.dec,
            n_points: 1,
            sum_t: 0.0,
            sum_t2: 0.0,
            sum_x: 0.0,
            sum_tx: 0.0,
            sum_y: 0.0,
            sum_ty: 0.0,
            last_epoch: first.mjd_tt(),
            last_magnitude: first.photometry().magnitude,
            mean_variance: observation_variance(coord),
        }
    }

    /// Number of detections.
    pub(crate) fn n_points(&self) -> usize {
        self.n_points
    }

    /// Epoch of the last detection, MJD (TT).
    pub(crate) fn last_epoch(&self) -> f64 {
        self.last_epoch
    }

    /// Magnitude of the last detection.
    pub(crate) fn last_magnitude(&self) -> f64 {
        self.last_magnitude
    }

    /// Position of the first detection (without errors).
    pub(crate) fn first_position(&self) -> EquCoord {
        EquCoord::new(self.ra_ref, 0.0, self.dec_ref, 0.0)
    }

    /// Add a detection later than every previous one.
    pub(crate) fn push(&mut self, observation: &Observation) {
        let coord = observation.equ_coord();
        let t = observation.mjd_tt() - self.epoch_ref;
        let x = wrap_angle(coord.ra - self.ra_ref) * self.dec_ref.cos();
        let y = coord.dec - self.dec_ref;
        self.sum_t += t;
        self.sum_t2 += t * t;
        self.sum_x += x;
        self.sum_tx += t * x;
        self.sum_y += y;
        self.sum_ty += t * y;
        self.n_points += 1;
        self.last_epoch = observation.mjd_tt();
        self.last_magnitude = observation.photometry().magnitude;
        let variance = observation_variance(coord);
        self.mean_variance += (variance - self.mean_variance) / self.n_points as f64;
    }

    /// Slopes and intercepts `(b_x, a_x, b_y, a_y)` of the fit.
    fn coefficients(&self) -> (f64, f64, f64, f64) {
        let n = self.n_points as f64;
        let denominator = (n * self.sum_t2 - self.sum_t * self.sum_t).max(f64::EPSILON);
        let slope_x = (n * self.sum_tx - self.sum_t * self.sum_x) / denominator;
        let intercept_x = (self.sum_x - slope_x * self.sum_t) / n;
        let slope_y = (n * self.sum_ty - self.sum_t * self.sum_y) / denominator;
        let intercept_y = (self.sum_y - slope_y * self.sum_t) / n;
        (slope_x, intercept_x, slope_y, intercept_y)
    }

    /// The fitted position at `epoch` (without errors). Meaningful from two
    /// detections at distinct epochs.
    pub(crate) fn predict(&self, epoch: f64) -> EquCoord {
        let (slope_x, intercept_x, slope_y, intercept_y) = self.coefficients();
        let t = epoch - self.epoch_ref;
        let ra = self.ra_ref + (intercept_x + slope_x * t) / self.dec_ref.cos();
        let dec = self.dec_ref + intercept_y + slope_y * t;
        EquCoord::new(ra, 0.0, dec, 0.0)
    }

    /// Variance of the fitted position at `epoch`, summed over the two axes,
    /// in rad²: the mean detection variance times the leverage
    /// `1/n + (t − t̄)² / Σ(tᵢ − t̄)²`.
    pub(crate) fn prediction_variance(&self, epoch: f64) -> f64 {
        let n = self.n_points as f64;
        let t = epoch - self.epoch_ref;
        let t_mean = self.sum_t / n;
        let sxx = (self.sum_t2 - self.sum_t * self.sum_t / n).max(f64::EPSILON);
        self.mean_variance * (1.0 / n + (t - t_mean).powi(2) / sxx)
    }
}

#[cfg(test)]
mod tests {
    use photom::observation_dataset::observation::Observation;
    use proptest::prelude::*;

    use super::*;
    use crate::seeding::tracklet::test_support::dataset;

    #[test]
    fn wrap_angle_is_in_minus_pi_pi() {
        assert!((wrap_angle(2.0 * std::f64::consts::PI - 0.1) + 0.1).abs() < 1e-12);
        assert!((wrap_angle(0.1) - 0.1).abs() < 1e-12);
    }

    proptest! {
        /// Detections on a uniform motion are predicted at any epoch, also
        /// across ra = 0, and the leverage grows away from the data.
        #[test]
        fn prop_uniform_motion_is_predicted(
            ra0 in 0.0..std::f64::consts::TAU,
            dec0 in -1.2..1.2f64,
            rate_ra in -0.05..0.05f64,
            rate_dec in -0.05..0.05f64,
            n in 2usize..8,
        ) {
            let rows: Vec<_> = (0..n)
                .map(|k| {
                    let t = k as f64 * 0.01;
                    let ra = (ra0 + rate_ra * t / dec0.cos()).rem_euclid(std::f64::consts::TAU);
                    (k as u64, ra, dec0 + rate_dec * t, 60000.0 + t, 20.0)
                })
                .collect();
            let ds = dataset(&rows);
            let obs: Vec<&Observation> = ds.iter_observations().collect();
            let mut fit = TrackFit::new(obs[0]);
            obs[1..].iter().for_each(|o| fit.push(o));
            prop_assert_eq!(fit.n_points(), n);
            let t = 0.1;
            let expected = EquCoord::new(
                ra0 + rate_ra * t / dec0.cos(), 0.0, dec0 + rate_dec * t, 0.0,
            );
            prop_assert!(fit.predict(60000.0 + t).angular_separation(&expected) < 1e-9);
            let mid = 60000.0 + (n - 1) as f64 * 0.005;
            prop_assert!(fit.prediction_variance(60001.0) > fit.prediction_variance(mid));
        }
    }
}
