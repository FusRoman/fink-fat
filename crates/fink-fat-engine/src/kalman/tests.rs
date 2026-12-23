//! Tests of the filter through its public API, on the synthetic scenarios
//! of [`test_support`](super::test_support).

use nalgebra::{Matrix2, Matrix6, Vector2, Vector3, Vector6};
use photom::coordinates::equatorial::EquCoord;
use proptest::prelude::*;

use super::{
    KalmanConfig, KalmanFilter, OrbitPrior, PredictError, SkyGaussian,
    attributable::{attributable_to_cartesian, cartesian_to_attributable, jacobian_attr_to_cart},
    constants::{C_AU_PER_DAY, MIN_RHO_AU},
    sky::{self, wrap_angle},
    test_support::*,
    update::{NIS_EMA_ALPHA, next_nis_ema},
};

/// Any observer within the inner solar system.
fn any_observer() -> impl Strategy<Value = (Vector3<f64>, Vector3<f64>)> {
    (
        prop::array::uniform3(-1.5f64..1.5),
        prop::array::uniform3(-0.02f64..0.02),
    )
        .prop_map(|(r, v)| (Vector3::from(r), Vector3::from(v)))
}

/// Any attributable state away from the poles.
fn any_attributable() -> impl Strategy<Value = Vector6<f64>> {
    (
        0.0f64..std::f64::consts::TAU,
        -1.3f64..1.3,
        -0.05f64..0.05,
        -0.05f64..0.05,
        0.05f64..50.0,
        -0.05f64..0.05,
    )
        .prop_map(|(ra, dec, ra_dot, dec_dot, rho, rho_dot)| {
            Vector6::new(ra, dec, ra_dot, dec_dot, rho, rho_dot)
        })
}

// ── Attributable coordinates ────────────────────────────────────────────────

proptest! {
    /// Attributable → Cartesian → attributable is the identity.
    #[test]
    fn attributable_round_trips_through_cartesian(
        attr in any_attributable(),
        (r_obs, v_obs) in any_observer(),
    ) {
        let cart = attributable_to_cartesian(&attr, &r_obs, &v_obs);
        let back = cartesian_to_attributable(&cart, &r_obs, &v_obs);
        prop_assert!(wrap_angle(back[0] - attr[0]).abs() < 1e-12);
        prop_assert!((back[1] - attr[1]).abs() < 1e-12);
        prop_assert!((back[2] - attr[2]).abs() < 1e-12);
        prop_assert!((back[3] - attr[3]).abs() < 1e-12);
        prop_assert!((back[4] - attr[4]).abs() < 1e-12 * attr[4]);
        prop_assert!((back[5] - attr[5]).abs() < 1e-12);
    }

    /// The Jacobian of the conversion matches central finite differences.
    #[test]
    fn the_jacobian_matches_finite_differences(
        attr in any_attributable(),
        (r_obs, v_obs) in any_observer(),
    ) {
        let jacobian = jacobian_attr_to_cart(&attr);
        let to_vector = |a: &Vector6<f64>| {
            let c = attributable_to_cartesian(a, &r_obs, &v_obs);
            Vector6::new(c.pos.x, c.pos.y, c.pos.z, c.vel.x, c.vel.y, c.vel.z)
        };
        for k in 0..6 {
            let h = 1e-6 * attr[k].abs().max(1e-3);
            let mut plus = attr;
            let mut minus = attr;
            plus[k] += h;
            minus[k] -= h;
            let numeric = (to_vector(&plus) - to_vector(&minus)) / (2.0 * h);
            let analytic = jacobian.column(k);
            let scale = analytic.amax().max(1e-6);
            prop_assert!(
                (numeric - analytic).amax() < 1e-5 * scale,
                "column {k}: analytic {analytic:?} numeric {numeric:?}"
            );
        }
    }
}

// ── Prediction ──────────────────────────────────────────────────────────────

proptest! {
    /// A predicted covariance stays symmetric and positive semi-definite.
    #[test]
    fn a_predicted_covariance_is_symmetric_psd(
        dt in prop_oneof![0.001f64..1.0, 1.0f64..60.0],
        a in 2.0f64..3.5,
        nis_ema in prop::option::of(0.0f64..50.0),
    ) {
        let mut filter = filter_on(&circular_object(a, 0.2), moderate_covariance());
        filter.nis_ema = nis_ema;
        let predicted = filter
            .predict(&KalmanConfig::default(), T0 + dt, &observer_at(T0 + dt))
            .expect("a main-belt orbit propagates");
        let p = predicted.covariance();
        prop_assert!(relative_asymmetry(p) < 1e-9, "asymmetry {}", relative_asymmetry(p));
        prop_assert!(relative_min_eigenvalue(p) > -1e-9, "min eigenvalue {}", relative_min_eigenvalue(p));
        prop_assert_eq!(predicted.epoch(), T0 + dt);
        prop_assert_eq!(predicted.nis_ema(), nis_ema);
    }

    /// Predicting out and back returns the starting state: the arcs of the
    /// object between emission epochs cancel.
    #[test]
    fn predicting_out_and_back_returns_the_starting_state(
        dt in prop_oneof![-30.0f64..-0.01, 0.01f64..30.0],
        a in 2.0f64..3.5,
    ) {
        let config = KalmanConfig::default();
        let filter = filter_on(&circular_object(a, 0.3), moderate_covariance());
        let out = filter
            .predict(&config, T0 + dt, &observer_at(T0 + dt))
            .expect("outbound");
        let back = out.predict(&config, T0, &observer_at(T0)).expect("back");
        let (x0, x1) = (filter.state(), back.state());
        prop_assert!(wrap_angle(x1[0] - x0[0]).abs() < 1e-9);
        prop_assert!((x1[1] - x0[1]).abs() < 1e-9);
        prop_assert!((x1[4] - x0[4]).abs() < 1e-9);
        prop_assert!((x1[2] - x0[2]).abs() < 1e-9);
        prop_assert!((x1[3] - x0[3]).abs() < 1e-9);
        prop_assert!((x1[5] - x0[5]).abs() < 1e-9);
    }
}

#[test]
fn predicting_to_the_same_epoch_changes_nothing() {
    let filter = filter_on(&main_belt_object(), moderate_covariance());
    let same = filter
        .predict(&KalmanConfig::default(), T0, &observer_at(T0))
        .expect("a zero-length prediction");
    assert!((same.state() - filter.state()).amax() < 1e-12);
    let relative = (same.covariance() - filter.covariance()).amax() / filter.covariance().amax();
    assert!(relative < 1e-9, "covariance moved by {relative}");
}

#[test]
fn a_prediction_grows_the_sky_uncertainty() {
    let filter = filter_on(&main_belt_object(), moderate_covariance());
    let config = KalmanConfig::default();
    let mut previous = filter.sky_covariance().trace();
    for days in [1.0, 5.0, 20.0] {
        let predicted = filter
            .predict(&config, T0 + days, &observer_at(T0 + days))
            .expect("propagates");
        let trace = predicted.sky_covariance().trace();
        assert!(trace > previous, "after {days} days: {trace} ≤ {previous}");
        previous = trace;
    }
}

#[test]
fn a_range_below_the_minimum_is_refused() {
    let mut attr = attributable_of(&main_belt_object(), T0);
    attr[4] = MIN_RHO_AU / 10.0;
    attr[5] = 0.0;
    let filter = KalmanFilter::new(attr, moderate_covariance(), T0, observer_at(T0));
    let result = filter.predict(&KalmanConfig::default(), T0 + 0.01, &observer_at(T0 + 0.01));
    assert!(
        matches!(result, Err(PredictError::IllConditionedRange { .. })),
        "{result:?}"
    );
}

#[test]
fn the_prediction_accounts_for_the_light_time() {
    // The truth's own prediction is the reference: predicted without
    // light-time, the object would sit `ω·τ` further along its track.
    let config = KalmanConfig::default();
    let filter = filter_on(&main_belt_object(), moderate_covariance());
    let epoch = T0 + 10.0;
    let observer = observer_at(epoch);
    let predicted = filter
        .predict(&config, epoch, &observer)
        .expect("propagates");
    let tau = predicted.range() / C_AU_PER_DAY;

    // The object's heliocentric state at the emission epoch, recomputed
    // from the prediction, must be at the two-body position of `t − τ`:
    // an object `τ` later would be `v·τ` (~ 1e-4 AU) away.
    let emitted = predicted.to_cartesian();
    let start = filter.to_cartesian();
    let t_start_emit = T0 - filter.range() / C_AU_PER_DAY;
    let reference = outfit::kepler::propagate_universal(
        &start.pos,
        &start.vel,
        t_start_emit,
        epoch - tau,
        outfit::kepler::SolverType::default(),
    )
    .expect("reference propagation");
    assert!(
        (emitted.pos - reference.r1).norm() < 1e-8,
        "{}",
        (emitted.pos - reference.r1).norm()
    );
}

// ── Innovation ──────────────────────────────────────────────────────────────

#[test]
fn the_ra_residual_wraps_across_zero() {
    let mut filter = filter_on(&main_belt_object(), moderate_covariance());
    filter.state[0] = std::f64::consts::TAU - 1e-6;
    let z = EquCoord::new(1e-6, ARCSEC, filter.state()[1], ARCSEC);
    let innovation = filter
        .innovation(&KalmanConfig::default(), &z)
        .expect("invertible");
    assert!((innovation.residual()[0] - 2e-6).abs() < 1e-15);
    assert!(innovation.residual()[1].abs() < 1e-15);
}

proptest! {
    /// `d²` is `νᵀ S⁻¹ ν` with `S = H P Hᵀ + R + σ_model²·I`, and the
    /// density is the Gaussian's of [`SkyGaussian`] — whatever the scale of
    /// `S`: the regularization only acts on a near-singular one.
    #[test]
    fn the_innovation_matches_an_independent_computation(
        offset_ra in -20.0f64..20.0,
        offset_dec in -20.0f64..20.0,
        sigma in 0.01f64..2.0,
        model_noise in 0.0f64..3.0,
        covariance_scale in 1e-4f64..10.0,
    ) {
        let config = KalmanConfig { model_noise: model_noise * ARCSEC, ..KalmanConfig::default() };
        let filter = filter_on(&main_belt_object(), moderate_covariance() * covariance_scale);
        let (ra, dec) = (filter.state()[0], filter.state()[1]);
        let z = EquCoord::new(
            ra + offset_ra * ARCSEC,
            sigma * ARCSEC,
            dec + offset_dec * ARCSEC,
            sigma * ARCSEC,
        );
        let innovation = filter.innovation(&config, &z).expect("invertible");

        let s = filter.sky_covariance()
            + Matrix2::from_diagonal(&Vector2::new(z.ra_error.powi(2), z.dec_error.powi(2)))
            + Matrix2::identity() * config.model_noise.powi(2);
        prop_assert!((innovation.covariance() - s).amax() <= 1e-12 * s.amax());
        let nu = Vector2::new(z.ra - ra, z.dec - dec);
        let d2 = (nu.transpose() * s.try_inverse().unwrap() * nu)[(0, 0)];
        prop_assert!((innovation.d2() - d2).abs() < 1e-9 * d2.max(1e-3));

        let density = SkyGaussian::new(ra, dec, s).unwrap().density(z.ra, z.dec);
        if density > 0.0 {
            let log_error = (innovation.density().ln() - density.ln()).abs();
            prop_assert!(log_error < 1e-9 * (1.0 + d2), "Δ ln N = {log_error}, d² = {d2}");
        } else {
            // Far in the tail (d² of order 10³ and beyond) both densities
            // underflow to 0.
            prop_assert_eq!(innovation.density(), 0.0);
        }
    }
}

// ── Update ──────────────────────────────────────────────────────────────────

/// A filter predicted one day ahead and a measurement there.
fn predicted_and_measurement(offset: [f64; 2], sigma: f64) -> (KalmanFilter, EquCoord) {
    let config = KalmanConfig::default();
    let filter = filter_on(&main_belt_object(), moderate_covariance());
    let predicted = filter
        .predict(&config, T0 + 1.0, &observer_at(T0 + 1.0))
        .expect("propagates");
    let z = EquCoord::new(
        predicted.state()[0] + offset[0] * ARCSEC,
        sigma * ARCSEC,
        predicted.state()[1] + offset[1] * ARCSEC,
        sigma * ARCSEC,
    );
    (predicted, z)
}

proptest! {
    /// The Joseph form equals the standard form `P − K S Kᵀ` on a
    /// well-conditioned update (up to the regularization of `S`, a relative
    /// jitter of `1e-6`), keeps `P` symmetric PSD and never grows the sky
    /// uncertainty.
    #[test]
    fn an_update_is_the_kalman_update(
        offset_ra in -3.0f64..3.0,
        offset_dec in -3.0f64..3.0,
        sigma in 0.1f64..3.0,
    ) {
        let config = KalmanConfig::default();
        let (predicted, z) = predicted_and_measurement([offset_ra, offset_dec], sigma);
        let innovation = predicted.innovation(&config, &z).expect("invertible");
        let updated = predicted.update(&config, &innovation);

        let p = predicted.covariance();
        let h = super::update::OBSERVATION_JACOBIAN;
        let gain = p * h.transpose() * innovation.covariance_inv();
        let standard: Matrix6<f64> = p - gain * innovation.covariance() * gain.transpose();
        let relative = (updated.covariance() - standard).amax() / p.amax();
        prop_assert!(relative < 1e-5, "Joseph vs standard: {relative}");

        let state = predicted.state() + gain * innovation.residual();
        prop_assert!(wrap_angle(updated.state()[0] - state[0]).abs() < 1e-15);
        prop_assert!((updated.state().rows(1, 5) - state.rows(1, 5)).amax() < 1e-12);

        prop_assert!(relative_asymmetry(updated.covariance()) < 1e-9);
        prop_assert!(relative_min_eigenvalue(updated.covariance()) > -1e-9);
        prop_assert!(updated.sky_covariance()[(0, 0)] <= predicted.sky_covariance()[(0, 0)]);
        prop_assert!(updated.sky_covariance()[(1, 1)] <= predicted.sky_covariance()[(1, 1)]);
        prop_assert_eq!(updated.epoch(), predicted.epoch());
    }

    /// The NIS EMA is the NIS itself first, then `α·NIS + (1 − α)·EMA`.
    #[test]
    fn the_nis_ema_follows_its_recurrence(previous in 0.0f64..50.0, nis in 0.0f64..50.0) {
        prop_assert_eq!(next_nis_ema(None, nis), nis);
        let ema = next_nis_ema(Some(previous), nis);
        prop_assert!((ema - (NIS_EMA_ALPHA * nis + (1.0 - NIS_EMA_ALPHA) * previous)).abs() < 1e-12);
        prop_assert!(ema >= previous.min(nis) && ema <= previous.max(nis));
    }
}

#[test]
fn an_update_records_its_nis() {
    let config = KalmanConfig::default();
    let (predicted, z) = predicted_and_measurement([1.0, -1.0], 0.5);
    let innovation = predicted.innovation(&config, &z).expect("invertible");
    let updated = predicted.update(&config, &innovation);
    assert_eq!(updated.nis_ema(), Some(innovation.d2()));
    let again = updated.update(
        &config,
        &updated.innovation(&config, &z).expect("invertible"),
    );
    assert!(again.nis_ema().unwrap() < innovation.d2());
}

#[test]
fn a_measurement_on_the_prediction_leaves_the_state_unchanged() {
    let config = KalmanConfig::default();
    let (predicted, z) = predicted_and_measurement([0.0, 0.0], 0.5);
    let updated = predicted.update(
        &config,
        &predicted.innovation(&config, &z).expect("invertible"),
    );
    assert!((updated.state() - predicted.state()).amax() < 1e-15);
}

// ── Statistics ──────────────────────────────────────────────────────────────

/// Mean NIS and fraction under the 95 % gate of `χ²(2)`, over filters drawn
/// from their own covariance (`moderate_covariance() · covariance_scale`)
/// around the truth, predicted one day and measured with a declared error of
/// `sigma` arcsec — the measurement being off by that error *and* the model
/// noise `model_noise` arcsec, which is what `model_noise` stands for.
fn nis_statistics(model_noise: f64, sigma: f64, covariance_scale: f64) -> (f64, f64) {
    let config = KalmanConfig {
        model_noise: model_noise * ARCSEC,
        ..KalmanConfig::default()
    };
    let truth = filter_on(&main_belt_object(), Matrix6::identity() * 1e-30);
    let epoch = T0 + 1.0;
    let (true_ra, true_dec) = true_sky_position(&truth, &config, epoch);
    let covariance = moderate_covariance() * covariance_scale;
    let total = (sigma * sigma + model_noise * model_noise).sqrt() * ARCSEC;
    let mut noise = Gaussian::new(7);

    let n_trials = 2_000;
    let mut sum = 0.0;
    let mut n_inside_95 = 0;
    for _ in 0..n_trials {
        let mut filter = truth.clone();
        filter.state += noise.sample_from(&covariance);
        filter.covariance = covariance;
        let predicted = filter
            .predict(&config, epoch, &observer_at(epoch))
            .expect("propagates");
        let z = EquCoord::new(
            true_ra + total * noise.sample(),
            sigma * ARCSEC,
            true_dec + total * noise.sample(),
            sigma * ARCSEC,
        );
        let nis = predicted.innovation(&config, &z).expect("invertible").d2();
        sum += nis;
        n_inside_95 += usize::from(nis <= 5.991);
    }
    (sum / n_trials as f64, n_inside_95 as f64 / n_trials as f64)
}

/// The predicted innovation is consistent — its NIS follows `χ²(2)` — at
/// any scale: sub-arcsecond filter and astrometry without model noise,
/// milli-arcsecond astrometry with a 2″ model noise.
#[test]
fn the_nis_follows_a_chi2_with_two_degrees_of_freedom() {
    for (model_noise, sigma, covariance_scale) in [(0.0, 0.3, 1e-2), (2.0, 0.05, 1.0)] {
        let (mean, inside) = nis_statistics(model_noise, sigma, covariance_scale);
        // χ²(2): mean 2, standard error of the mean 2/√n ≈ 0.045.
        assert!(
            (mean - 2.0).abs() < 0.2,
            "σ_model {model_noise}″, σ {sigma}″: mean NIS {mean}"
        );
        // Binomial standard error √(0.95·0.05/n) ≈ 0.005.
        assert!(
            (inside - 0.95).abs() < 0.02,
            "σ_model {model_noise}″, σ {sigma}″: fraction inside the 95 % gate {inside}"
        );
    }
}

/// A filter started with a 20 % range error, fed two sub-arcsecond
/// measurements a night for ten nights, converges onto the truth (the
/// two-body truth: no model noise).
#[test]
fn a_filter_converges_on_a_tracked_object() {
    let config = KalmanConfig {
        model_noise: 0.0,
        ..KalmanConfig::default()
    };
    let truth = filter_on(&main_belt_object(), Matrix6::identity() * 1e-30);
    let sigma = 0.2 * ARCSEC;
    let mut noise = Gaussian::new(11);

    let start = truth.state();
    let mut state = *start;
    state[4] *= 1.2;
    let prior = OrbitPrior::default().covariance(&state);
    let mut filter = KalmanFilter::new(state, prior, T0, observer_at(T0));

    let mut last_residual = f64::INFINITY;
    for night in 0..10 {
        for exposure in [0.0, 0.03] {
            let epoch = T0 + f64::from(night) * 3.0 + exposure;
            if epoch == T0 {
                continue;
            }
            let (ra, dec) = true_sky_position(&truth, &config, epoch);
            let z = noisy_measurement(ra, dec, sigma, &mut noise);
            let predicted = filter
                .predict(&config, epoch, &observer_at(epoch))
                .expect("propagates");
            let innovation = predicted.innovation(&config, &z).expect("invertible");
            assert!(
                innovation.d2() < 50.0,
                "night {night}: NIS {}",
                innovation.d2()
            );
            last_residual = innovation.residual().norm();
            filter = predicted.update(&config, &innovation);
        }
    }

    let end = T0 + 27.03;
    let true_end = truth
        .predict(&config, end, &observer_at(end))
        .expect("truth propagates");
    let rho_error = (filter.range() - true_end.range()).abs() / true_end.range();
    assert!(rho_error < 0.02, "relative range error {rho_error}");
    assert!(
        last_residual < 10.0 * sigma,
        "last residual {} arcsec",
        last_residual / ARCSEC
    );
    let sigma_rho = filter.covariance()[(4, 4)].sqrt();
    assert!(
        (filter.range() - true_end.range()).abs() < 5.0 * sigma_rho,
        "range error {} AU for σ_ρ = {sigma_rho} AU",
        (filter.range() - true_end.range()).abs()
    );
}

// ── Initialisation and snapshot ─────────────────────────────────────────────

#[test]
fn from_orbit_finds_the_apparent_angles() {
    // The orbit is the object's state at the emission epoch of a
    // measurement at `T0`, so the filter must find the truth's angles.
    let object = main_belt_object();
    let truth = attributable_of(&object, T0);
    let t_emit = T0 - truth[4] / C_AU_PER_DAY;
    let orbit = outfit::OrbitalElements::from_orbital_state(&object.pos, &object.vel, t_emit);

    let filter = KalmanFilter::from_orbit(&orbit, T0, &observer_at(T0), &OrbitPrior::default())
        .expect("a bound orbit");
    let x = filter.state();
    // The same light-time fixed point as the prediction; the orbit goes
    // through equinoctial elements, so agreement to their round-off.
    assert!(wrap_angle(x[0] - truth[0]).abs() < 1e-4 * ARCSEC);
    assert!((x[1] - truth[1]).abs() < 1e-4 * ARCSEC);
    assert!((x[4] - truth[4]).abs() < 1e-9);
    assert_eq!(filter.epoch(), T0);
    assert_eq!(filter.covariance(), &OrbitPrior::default().covariance(x));
    assert_eq!(filter.nis_ema(), None);
}

proptest! {
    /// The snapshot gives the very same filter back.
    #[test]
    fn a_filter_round_trips_through_its_snapshot(
        attr in any_attributable(),
        (r_obs, v_obs) in any_observer(),
        epoch in 50_000.0f64..70_000.0,
        universal_anomaly in prop::option::of(-10.0f64..10.0),
        nis_ema in prop::option::of(0.0f64..100.0),
        sigmas in prop::array::uniform6(1e-8f64..1.0),
    ) {
        let mut filter = KalmanFilter::new(
            attr,
            diagonal(sigmas),
            epoch,
            super::Observer::new(r_obs, v_obs),
        );
        filter.universal_anomaly = universal_anomaly;
        filter.nis_ema = nis_ema;
        let back = KalmanFilter::from_snapshot(&filter.to_snapshot());
        prop_assert!(back == filter);
    }
}

// ── Model noise ─────────────────────────────────────────────────────────────

proptest! {
    /// The model noise is added in quadrature to the measurement's own
    /// error, and nothing else inflates `S`: a tight, well-conditioned `S`
    /// is left as it is.
    #[test]
    fn the_model_noise_is_added_in_quadrature(
        sigma in 0.001f64..1.0,
        model_noise in 0.0f64..5.0,
    ) {
        let config = KalmanConfig { model_noise: model_noise * ARCSEC, ..KalmanConfig::default() };
        let filter = filter_on(&main_belt_object(), moderate_covariance() * 1e-6);
        let z = EquCoord::new(filter.state()[0], sigma * ARCSEC, filter.state()[1], sigma * ARCSEC);
        let innovation = filter.innovation(&config, &z).expect("invertible");

        let variance = (sigma * sigma + model_noise * model_noise) * ARCSEC * ARCSEC;
        prop_assert!((innovation.noise()[(0, 0)] - variance).abs() <= 1e-12 * variance);
        prop_assert!((innovation.noise()[(1, 1)] - variance).abs() <= 1e-12 * variance);
        prop_assert_eq!(innovation.noise()[(0, 1)], 0.0);
        let expected = filter.sky_covariance() + innovation.noise();
        prop_assert!((innovation.covariance() - expected).amax() <= 1e-12 * expected.amax());
    }
}

/// A tight but well-conditioned `S` (0.05″) passes the regularization
/// untouched: it only acts on near-singular matrices.
#[test]
fn a_tight_innovation_covariance_is_not_inflated() {
    let tight = Matrix2::from_diagonal(&Vector2::new(
        (0.05 * ARCSEC).powi(2),
        (0.05 * ARCSEC).powi(2),
    ));
    assert_eq!(sky::regularize_covariance_2x2(tight), tight);
}
