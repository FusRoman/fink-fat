//! [`KalmanFilter`]: the state of the topocentric Kalman filter, and its
//! predict / innovation / update cycle.

use nalgebra::{Matrix2, Matrix6, Vector6};
use outfit::OrbitalElements;
use photom::coordinates::equatorial::EquCoord;

use super::{
    attributable::{CartesianState, attributable_to_cartesian, jacobian_attr_to_cart},
    config::KalmanConfig,
    innovation::Innovation,
    observer::Observer,
    predict::{PredictError, propagate},
    update::{OBSERVATION_JACOBIAN, apply_update},
};

/// The topocentric Kalman filter of one solar-system object.
///
/// # State space
///
/// The state is expressed in **attributable coordinates** (Milani et al.
/// 2007): the measured sky angles are two of its components, so the
/// observation model is linear and exact, and a 2-D angular measurement
/// never meets the rank deficiency a Cartesian state would have.
///
/// $$\mathbf{x} = (\alpha,\, \delta,\, \dot{\alpha},\, \dot{\delta},\, \rho,\, \dot{\rho})^\top$$
///
/// | Index | Symbol | Description | Unit |
/// |-------|--------|-------------|------|
/// | 0 | $\alpha$ | Right ascension, equatorial J2000, *apparent* | rad |
/// | 1 | $\delta$ | Declination, equatorial J2000, *apparent* | rad |
/// | 2 | $\dot{\alpha}$ | RA rate (true, not $\cos\delta$-reduced) | rad/day |
/// | 3 | $\dot{\delta}$ | Dec rate | rad/day |
/// | 4 | $\rho$ | Topocentric range | AU |
/// | 5 | $\dot{\rho}$ | Topocentric range rate | AU/day |
///
/// The angles are *apparent*, like the survey's astrometry: the Cartesian
/// form of the state ([`Self::to_cartesian`]) is the object's true
/// heliocentric state at the emission epoch `epoch − ρ/c`, ecliptic J2000.
///
/// # Cycle
///
/// 1. [`Self::predict`] carries the state to the epoch of the next
///    measurement, seen from the observer of that epoch (two-body motion,
///    light time, process noise, adaptive inflation — see
///    [`predict`](super::predict));
/// 2. [`Self::innovation`] compares a measurement with the prediction; its
///    [`Innovation::d2`] is the χ² gate statistic;
/// 3. [`Self::update`] folds the measurement in (Joseph form — see
///    [`update`](super::update)).
///
/// The filter is plain data: it holds no reference to its tuning
/// ([`KalmanConfig`]) nor to any ephemeris, both passed to the methods that
/// need them.
#[derive(Clone, PartialEq)]
pub struct KalmanFilter {
    pub(crate) state: Vector6<f64>,
    pub(crate) covariance: Matrix6<f64>,
    pub(crate) epoch: f64,
    pub(crate) observer: Observer,
    /// Universal anomaly of the last propagation, the initial guess of the
    /// next Kepler solve.
    pub(crate) universal_anomaly: Option<f64>,
    /// Exponentially smoothed NIS of past updates, `None` before the first
    /// one; drives the adaptive covariance inflation of [`Self::predict`].
    pub(crate) nis_ema: Option<f64>,
}

impl KalmanFilter {
    /// A filter of attributable `state` and `covariance` at `epoch`
    /// (MJD TT), seen from `observer`, with no update history.
    pub fn new(
        state: Vector6<f64>,
        covariance: Matrix6<f64>,
        epoch: f64,
        observer: Observer,
    ) -> Self {
        Self {
            state,
            covariance,
            epoch,
            observer,
            universal_anomaly: None,
            nis_ema: None,
        }
    }

    /// The attributable state `(α, δ, α̇, δ̇, ρ, ρ̇)`.
    pub fn state(&self) -> &Vector6<f64> {
        &self.state
    }

    /// The covariance of [`Self::state`].
    pub fn covariance(&self) -> &Matrix6<f64> {
        &self.covariance
    }

    /// The epoch of the state, MJD TT.
    pub fn epoch(&self) -> f64 {
        self.epoch
    }

    /// The observer the state is seen from, at [`Self::epoch`].
    pub fn observer(&self) -> &Observer {
        &self.observer
    }

    /// The universal anomaly of the last propagation, `None` before any.
    pub fn universal_anomaly(&self) -> Option<f64> {
        self.universal_anomaly
    }

    /// The smoothed NIS of past updates, `None` before the first one.
    pub fn nis_ema(&self) -> Option<f64> {
        self.nis_ema
    }

    /// The topocentric range `ρ`, AU.
    pub fn range(&self) -> f64 {
        self.state[4]
    }

    /// The sky covariance `H P Hᵀ` of `(α, δ)`, rad²: the upper-left 2 × 2
    /// block of the covariance.
    pub fn sky_covariance(&self) -> Matrix2<f64> {
        OBSERVATION_JACOBIAN * self.covariance * OBSERVATION_JACOBIAN.transpose()
    }

    /// The predicted sky position, with its 1-σ uncertainties (rad).
    pub fn sky_position(&self) -> EquCoord {
        let sigma_sky = self.sky_covariance();
        EquCoord::new(
            self.state[0],
            sigma_sky[(0, 0)].max(0.0).sqrt(),
            self.state[1],
            sigma_sky[(1, 1)].max(0.0).sqrt(),
        )
    }

    /// Heliocentric Cartesian state (ecliptic J2000) of the object: its true
    /// position and velocity at the emission epoch `epoch − ρ/c`.
    pub fn to_cartesian(&self) -> CartesianState {
        attributable_to_cartesian(
            &self.state,
            &self.observer.position,
            &self.observer.velocity,
        )
    }

    /// Covariance of [`Self::to_cartesian`], `J P Jᵀ` with `J` the Jacobian
    /// of the attributable-to-Cartesian conversion. Also the covariance of
    /// the topocentric offset, the observer state being deterministic.
    pub fn cartesian_covariance(&self) -> Matrix6<f64> {
        let j = jacobian_attr_to_cart(&self.state);
        j * self.covariance * j.transpose()
    }

    /// The osculating orbit of the state (ecliptic J2000), at
    /// [`Self::epoch`].
    pub fn to_orbit(&self) -> OrbitalElements {
        let cart = self.to_cartesian();
        OrbitalElements::from_orbital_state(&cart.pos, &cart.vel, self.epoch)
    }

    /// Predict the filter at `epoch` (MJD TT), seen from `observer` (the
    /// observer's heliocentric state at `epoch`). `self` is left untouched.
    ///
    /// # Errors
    /// [`PredictError`]: the Kepler solve failed, or the predicted geometry
    /// is degenerate (see [`predict`](super::predict)).
    pub fn predict(
        &self,
        config: &KalmanConfig,
        epoch: f64,
        observer: &Observer,
    ) -> Result<Self, PredictError> {
        propagate(self, config, epoch, observer)
    }

    /// The innovation of the sky measurement `z` against this filter, which
    /// must already sit at `z`'s epoch ([`Self::predict`]), with the model
    /// noise of `config` ([`KalmanConfig::model_noise`]).
    ///
    /// `None` when the innovation covariance is not invertible.
    pub fn innovation(&self, config: &KalmanConfig, z: &EquCoord) -> Option<Innovation> {
        Innovation::new(
            self.state[0],
            self.state[1],
            self.sky_covariance(),
            z,
            config.model_noise,
        )
    }

    /// The filter updated with the measurement `innovation` was computed
    /// from ([`Self::innovation`], on this very filter). Same epoch.
    ///
    /// The χ² gate is the caller's: test [`Innovation::d2`] first.
    pub fn update(&self, config: &KalmanConfig, innovation: &Innovation) -> Self {
        apply_update(self, config, innovation)
    }

    /// Convert to an owned snapshot, for persistence.
    pub fn to_snapshot(&self) -> KalmanFilterSnapshot {
        KalmanFilterSnapshot {
            state: self.state.into(),
            covariance: self.covariance.as_slice().try_into().expect("6 × 6"),
            epoch: self.epoch,
            r_obs: self.observer.position.into(),
            v_obs: self.observer.velocity.into(),
            universal_anomaly: self.universal_anomaly,
            nis_ema: self.nis_ema,
        }
    }

    /// Rebuild a filter from `snapshot`.
    pub fn from_snapshot(snapshot: &KalmanFilterSnapshot) -> Self {
        Self {
            state: Vector6::from_column_slice(&snapshot.state),
            covariance: Matrix6::from_column_slice(&snapshot.covariance),
            epoch: snapshot.epoch,
            observer: Observer::new(snapshot.r_obs.into(), snapshot.v_obs.into()),
            universal_anomaly: snapshot.universal_anomaly,
            nis_ema: snapshot.nis_ema,
        }
    }
}

/// Owned, `rkyv`-serializable form of a [`KalmanFilter`], as written in the
/// engine's snapshot and archive files.
///
/// nalgebra types have no `rkyv` support, so the vectors and matrices are
/// stored as plain arrays (column-major, nalgebra's own layout). The field
/// layout is part of the on-disk format: changing it needs a new snapshot
/// version.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct KalmanFilterSnapshot {
    /// Attributable state.
    pub state: [f64; 6],
    /// Covariance, column-major.
    pub covariance: [f64; 36],
    /// Epoch, MJD TT.
    pub epoch: f64,
    /// Observer heliocentric position, AU, ecliptic J2000.
    pub r_obs: [f64; 3],
    /// Observer heliocentric velocity, AU/day, ecliptic J2000.
    pub v_obs: [f64; 3],
    /// See [`KalmanFilter::universal_anomaly`].
    pub universal_anomaly: Option<f64>,
    /// See [`KalmanFilter::nis_ema`].
    pub nis_ema: Option<f64>,
}

impl From<&KalmanFilterSnapshot> for KalmanFilter {
    fn from(snapshot: &KalmanFilterSnapshot) -> Self {
        Self::from_snapshot(snapshot)
    }
}
