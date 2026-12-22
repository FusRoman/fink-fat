pub mod display;
pub mod propagate;
pub mod update;

use nalgebra::{Matrix2, Matrix6, Vector3, Vector6};
use outfit::OrbitalElements;
use photom::{coordinates::equatorial::EquCoord, observation_dataset::observation::Observation};

use crate::{
    engine_config::kalman_context::KalmanContext,
    error::KFUpdateError,
    topocentric_kf::{
        conversion::{CartesianState, attributable_to_cartesian, jacobian_attr_to_cart},
        single_kalman::{
            propagate::PropagateError,
            update::{OBSERVATION_JACOBIAN, update_kf},
        },
    },
};

/// Topocentric Kalman filter state vector in attributable coordinates.
///
/// # State space
///
/// The state is expressed in **attributable coordinates**, following the
/// formalism of Milani et al. (2007). This representation is chosen because
/// the observations (RA, Dec) correspond directly to state components,
/// making the observation Jacobian well-conditioned and avoiding the
/// structural rank deficiency that arises when a Cartesian 3-D state is
/// updated from 2-D angular observations.
///
/// The state vector is:
///
/// $$\mathbf{x} = (\alpha,\, \delta,\, \dot{\alpha},\, \dot{\delta},\, \rho,\, \dot{\rho})^\top$$
///
/// | Index | Symbol | Description | Unit |
/// |-------|--------|-------------|------|
/// | 0 | $\alpha$ | Right ascension | rad |
/// | 1 | $\delta$ | Declination | rad |
/// | 2 | $\dot{\alpha}$ | RA rate (true, not $\cos\delta$-reduced) | rad/day |
/// | 3 | $\dot{\delta}$ | Dec rate | rad/day |
/// | 4 | $\rho$ | Topocentric range | AU |
/// | 5 | $\dot{\rho}$ | Topocentric range rate | AU/day |
///
/// # Topocentric range parameterization
///
/// The topocentric range $\rho$ is the direct distance from the observer to
/// the object. It appears naturally in the geometric equations linking the
/// observer, the object, and the Sun:
///
/// $$\mathbf{r}_\text{helio} = \mathbf{r}_\text{obs} + \rho\,\hat{\mathbf{u}}$$
///
/// where $\hat{\mathbf{u}}$ is the unit line-of-sight vector.
///
/// # Initialization
///
/// A state is started from an orbit: the seeding's Gauss orbit, converted to
/// attributable coordinates with its covariance
/// ([`filter_from_orbit`](crate::topocentric_kf::lineage_filter::from_orbit::filter_from_orbit)).
///
/// # Observation model
///
/// At each update step, the observation vector is:
///
/// $$\mathbf{z} = (\alpha_\text{obs},\, \delta_\text{obs})^\top$$
///
/// The observation Jacobian $H \in \mathbb{R}^{2 \times 6}$ is:
///
/// $$H = \begin{pmatrix} 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 & 0 & 0 \end{pmatrix}$$
///
/// This is exact at the prediction point and requires no linearization,
/// which is a key advantage of the attributable parameterization.
///
/// # Propagation
///
/// Between observations, the state is propagated under **two-body
/// heliocentric motion** (see
/// [`propagate`]):
///
/// 1. The attributable state is converted to a heliocentric Cartesian state.
/// 2. The Cartesian state is propagated with universal-variable Kepler
///    (`outfit::kepler::propagate_universal`), from emission time to emission
///    time. The light time $\tau = \rho/c$ is refined by a bounded fixed-point
///    iteration, so the predicted angles are apparent, like the measured ones.
/// 3. The result is converted back to attributable coordinates relative to
///    the observer at the target epoch.
///
/// The covariance is transported in Cartesian space with the Keplerian
/// state-transition matrix built from the Lagrange coefficients
/// $\Phi = \begin{pmatrix} f I\_3 & g I\_3 \\ \dot f I\_3 & \dot g I\_3 \end{pmatrix}$,
/// optionally inflated by a fading-memory factor driven by the NIS EMA, and
/// augmented with a state-noise-compensation process noise $Q$ whose
/// intensity grows with $\Delta t$. $Q$ absorbs the unmodelled
/// accelerations (planetary perturbations, non-gravitational forces).
/// Annual aberration is not modelled.
///
/// # Reference
///
/// Milani, A. et al. (2007), *Orbit determination with topocentric
/// corrections*, Celestial Mechanics and Dynamical Astronomy.
#[derive(Clone)]
pub struct KFState<'state_lf> {
    /// State vector $\mathbf{x} \in \mathbb{R}^6$ in attributable coordinates.
    ///
    /// Layout: $(\alpha, \delta, \dot{\alpha}, \dot{\delta}, \rho, \dot{\rho})^\top$.
    pub state: Vector6<f64>,
    /// State covariance matrix $P \in \mathbb{R}^{6 \times 6}$ in attributable space.
    ///
    /// Off-diagonal terms couple angular position with angular rate
    /// (as expected after several updates) and $\rho$ with $\dot{\rho}$.
    pub covariance: Matrix6<f64>,

    /// Reference epoch of the state (MJD TT).
    pub epoch: f64,

    /// Observer heliocentric position at `kf.epoch` (AU), ecliptic J2000.
    pub r_obs: Vector3<f64>,
    /// Observer heliocentric velocity at `kf.epoch` (AU/day), ecliptic J2000.
    pub v_obs: Vector3<f64>,
    /// Universal anomaly of the last propagation, the initial guess of the
    /// next Kepler solve.
    pub universal_anomaly: Option<f64>,

    /// Exponentially-smoothed Normalized Innovation Squared (NIS) carried from
    /// past update steps.
    ///
    /// Drives the adaptive covariance inflation applied during propagation
    /// (see [`crate::topocentric_kf::single_kalman::propagate`]). Under a consistent filter
    /// the per-step NIS follows a $\chi^2(2)$ law (expected value 2); a
    /// persistently large smoothed value signals an over-confident covariance
    /// that pure two-body process noise fails to keep open, and triggers
    /// fading-memory inflation on the next prediction.
    ///
    /// `None` until the first measurement update has been applied (a state
    /// started from an orbit carries no innovation history yet).
    pub nis_ema: Option<f64>,

    /// Ephemerides, time scales and filter tuning shared by every state.
    pub shared_ctx: &'state_lf KalmanContext,
}

/// Owned, borrow-free snapshot of a [`KFState`], for persisting a
/// [`BranchCollection`](crate::topocentric_kf::branching::BranchCollection)
/// to disk across nights (see [`KFState::to_snapshot`]).
///
/// `shared_ctx` is deliberately absent: it borrows the (expensive, not
/// serializable) [`KalmanContext`], which the caller already holds and
/// re-supplies via [`KFStateSnapshot::into_kf_state`].
///
/// nalgebra vector/matrix types have no `rkyv` support, so they are stored as
/// plain `f64` arrays (column-major for matrices, matching nalgebra's own
/// in-memory layout).
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct KFStateSnapshot {
    pub state: [f64; 6],
    pub covariance: [f64; 36],
    pub epoch: f64,
    pub r_obs: [f64; 3],
    pub v_obs: [f64; 3],
    pub universal_anomaly: Option<f64>,
    pub nis_ema: Option<f64>,
}

impl<'state_lf> KFState<'state_lf> {
    /// Convert to an owned, borrow-free snapshot suitable for on-disk
    /// persistence (see [`KFStateSnapshot`]).
    pub fn to_snapshot(&self) -> KFStateSnapshot {
        KFStateSnapshot {
            state: self.state.as_slice().try_into().unwrap(),
            covariance: self.covariance.as_slice().try_into().unwrap(),
            epoch: self.epoch,
            r_obs: self.r_obs.as_slice().try_into().unwrap(),
            v_obs: self.v_obs.as_slice().try_into().unwrap(),
            universal_anomaly: self.universal_anomaly,
            nis_ema: self.nis_ema,
        }
    }
}

impl KFStateSnapshot {
    /// Reattach `shared_ctx` (supplied by the caller, who already holds the
    /// live [`KalmanContext`]) to rebuild a full [`KFState`].
    pub fn into_kf_state(self, shared_ctx: &KalmanContext) -> KFState<'_> {
        KFState {
            state: Vector6::from_column_slice(&self.state),
            covariance: Matrix6::from_column_slice(&self.covariance),
            epoch: self.epoch,
            r_obs: Vector3::from_column_slice(&self.r_obs),
            v_obs: Vector3::from_column_slice(&self.v_obs),
            universal_anomaly: self.universal_anomaly,
            nis_ema: self.nis_ema,
            shared_ctx,
        }
    }
}

impl<'state_lf> KFState<'state_lf> {
    /// Compute the $2\times2$ sky-plane covariance matrix $\Sigma_{sky} = HPH^\top$.
    ///
    /// In radians². With the constant observation Jacobian `H = [I₂ | 0]`
    /// this is the upper-left 2 × 2 block of `P`.
    pub fn sky_covariance(&self) -> Matrix2<f64> {
        OBSERVATION_JACOBIAN * self.covariance * OBSERVATION_JACOBIAN.transpose()
    }

    /// Compute the $6\times6$ Cartesian covariance $J P J^\top$, where $J$ is the
    /// Jacobian of the attributable-to-Cartesian conversion at the current state.
    ///
    /// Because [`Self::to_cartesian`] adds the deterministic observer state
    /// (`r_obs`, `v_obs`) to the propagated line-of-sight term, this covariance
    /// is valid both for the heliocentric position/velocity returned by
    /// [`Self::to_cartesian`] and for the topocentric offset
    /// (`to_cartesian().pos - r_obs`, `to_cartesian().vel - v_obs`): subtracting
    /// a deterministic constant does not change the covariance.
    pub fn cartesian_covariance(&self) -> Matrix6<f64> {
        let j = jacobian_attr_to_cart(&self.state);
        j * self.covariance * j.transpose()
    }

    /// Convert the filter state to Keplerian orbital elements.
    ///
    /// The state vector is stored in **attributable coordinates**
    /// $(\alpha, \delta, \dot{\alpha}, \dot{\delta}, \rho, \dot{\rho})$, not as
    /// a raw heliocentric Cartesian state. It must therefore first be mapped
    /// to a heliocentric Cartesian position/velocity via [`Self::to_cartesian`]
    /// (using the observer state stored at `self.epoch`) before orbital
    /// elements can be derived.
    pub fn to_orbit(&self) -> OrbitalElements {
        let cart = self.to_cartesian();
        OrbitalElements::from_orbital_state(&cart.pos, &cart.vel, self.epoch)
    }

    /// Propagate the filter state to a given epoch without consuming an
    /// observation.
    ///
    /// This is the read-only prediction primitive: it builds the state from
    /// which a [`SearchRegion`](crate::topocentric_kf::search_region::SearchRegion)
    /// is derived before any observation of the target epoch is associated.
    /// The observer heliocentric state at `t_prop` must be supplied by the
    /// caller (typically resolved from
    /// [`crate::topocentric_kf::observer_state::EphemState::helio_observer_state`]).
    /// Returns a new `KFState`, leaving `self` intact.
    ///
    /// Arguments
    /// ---------
    /// * `t_prop`    – Target epoch (MJD TT).
    /// * `r_obs_new` – Observer heliocentric position at `t_prop` (AU, ecliptic J2000).
    /// * `v_obs_new` – Observer heliocentric velocity at `t_prop` (AU/day, ecliptic J2000).
    ///
    /// Return
    /// ------
    /// * `Ok(KFState)` – Predicted state at `t_prop`.
    /// * `Err(PropagateError)` – If Kepler propagation or Jacobian inversion fails.
    pub fn predict(
        &self,
        t_prop: f64,
        r_obs_new: Vector3<f64>,
        v_obs_new: Vector3<f64>,
    ) -> Result<Self, PropagateError> {
        propagate::propagate_to_epoch(
            self,
            t_prop,
            r_obs_new,
            v_obs_new,
            self.shared_ctx.config.q0,
            self.shared_ctx.config.dt_ref,
        )
    }

    /// Perform a Kalman measurement update using a new $(RA, Dec)$ observation.
    ///
    /// # Update equations
    ///
    /// In attributable coordinates the observation function $h(\mathbf{x}) =
    /// (\alpha, \delta)$ is **linear and exact** — it is simply a selection of
    /// the first two state components (see `observation_jacobian`). The
    /// update therefore reduces to the standard (non-extended) Kalman filter
    /// equations:
    ///
    /// **Innovation:**
    /// $$\nu = z - h(\hat{x}^-)$$
    ///
    /// where $z = (RA_{\text{obs}}, Dec_{\text{obs}})^\top$.
    ///
    /// **Innovation covariance:**
    /// $$S = H P^- H^\top + R$$
    ///
    /// **Kalman gain:**
    /// $$K = P^- H^\top S^{-1}$$
    ///
    /// **Updated state:**
    /// $$\hat{x}^+ = \hat{x}^- + K \nu$$
    ///
    /// **Updated covariance (Joseph form):**
    /// $$(I - KH) P^- (I - KH)^\top + K R K^\top$$
    ///
    /// The Joseph form is used instead of the standard $P^+ = (I - KH)P^-$
    /// to preserve symmetry and positive-definiteness numerically.
    ///
    /// # Observation noise matrix
    ///
    /// The observation noise matrix $R \in \mathbb{R}^{2 \times 2}$ is
    /// diagonal and built directly from the 1-σ uncertainties stored in
    /// [`EquCoord`]:
    ///
    /// $$R = \begin{pmatrix} \sigma_{RA}^2 & 0 \\ 0 & \sigma_{Dec}^2 \end{pmatrix}$$
    ///
    /// where $\sigma_{RA}$ and $\sigma_{Dec}$ are in radians.
    ///
    /// # RA wrapping
    ///
    /// The RA component of the innovation is wrapped to $(-\pi, \pi]$ to
    /// handle the $0 / 2\pi$ boundary:
    ///
    /// $$\nu_{RA} = \text{wrap}(\nu_{RA})$$
    ///
    /// # Arguments
    ///
    /// * `new_obs`  – The new astrometric observation.
    ///
    /// # Returns
    ///
    /// * `Ok(KFState)` – Updated state and covariance at the same epoch as
    ///   the current state. The caller is responsible for propagating the
    ///   state to the observation epoch **before** calling this method.
    /// * `Err(KFUpdateError::SingularInnovationCovariance)` – If the
    ///   innovation covariance $S$ is not invertible.
    pub fn update(self, new_obs: &Observation) -> Result<Self, KFUpdateError> {
        update_kf(self, new_obs)
    }

    /// Convert the filter state to an observed sky position with propagated
    /// astrometric uncertainties.
    ///
    /// In **attributable coordinates**, the angular coordinates $(\alpha, \delta)$
    /// are directly the first two components of the state vector — no
    /// projection through a heliocentric Cartesian position is required.
    ///
    /// Uncertainties are propagated from the state covariance $P$ via the
    /// (constant, exact) observation model:
    ///
    /// $$\Sigma_{sky} = H P H^\top, \qquad H = \begin{pmatrix} 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 & 0 & 0 \end{pmatrix}$$
    ///
    /// ([`Self::sky_covariance`]), which reduces to reading off the
    /// $(\alpha, \alpha)$ and $(\delta, \delta)$ entries of $P$. The 1-σ
    /// errors are $\sigma_\alpha = \sqrt{(\Sigma_{sky})_{00}}$ and
    /// $\sigma_\delta = \sqrt{(\Sigma_{sky})_{11}}$, in radians.
    pub fn to_equ_coord(&self) -> EquCoord {
        let sigma_sky = self.sky_covariance();
        EquCoord::new(
            self.state[0],
            sigma_sky[(0, 0)].max(0.0).sqrt(),
            self.state[1],
            sigma_sky[(1, 1)].max(0.0).sqrt(),
        )
    }

    /// Heliocentric Cartesian state (ecliptic J2000) of the object, from the
    /// attributable state and the observer state stored at `self.epoch`.
    pub fn to_cartesian(&self) -> CartesianState {
        attributable_to_cartesian(&self.state, &self.r_obs, &self.v_obs)
    }
}
