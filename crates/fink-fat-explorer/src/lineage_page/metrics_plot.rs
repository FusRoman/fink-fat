use dioxus::prelude::*;

#[cfg(target_arch = "wasm32")]
use plotly::{
    common::{DashType, Line, Marker, Mode, Title},
    layout::{Axis, AxisType, Layout, Margin},
    Plot, Scatter,
};

use super::kf_replay::KfStep;
use super::metrics_plot_glossary::MetricsPlotGlossary;
use super::x_axis::XAxisUnit;
#[cfg(target_arch = "wasm32")]
use super::x_axis::{x_values_for_steps, XAxisValues};

/// χ² (2 d.o.f.) covariance-inflation threshold at 95% confidence — the same
/// value used by the engine's default `SingleKalmanConfig::inflation_chi2_threshold`
/// (`config/engine_config.yaml`'s `kalman_shared_context.config`). This is
/// *not* the association gate (`LineageFilterConfig::gate_chi2`, much
/// looser) — see [`super::metrics_plot_glossary`] for that distinction.
/// `pub(super)` so the glossary's tests can assert its displayed text
/// matches this value exactly rather than a copy that could drift.
#[cfg(any(target_arch = "wasm32", test))]
pub(super) const CHI2_GATE_95: f64 = 5.991;

/// Evolution of the per-point filter-consistency metrics as real
/// observations are absorbed: χ² (NIS) against the pre-update prediction,
/// angular separation from that prediction next to the search-region
/// radius, and the predictive log-likelihood (a proxy for the production
/// LLR — see [`KfStep::log_likelihood`]).
#[component]
pub fn MetricsPlot(replay: Vec<KfStep>, x_axis_unit: XAxisUnit) -> Element {
    rsx! {
        div { class: "card bg-base-100 shadow-sm flex-1",
            div { class: "card-body gap-4",
                div { class: "flex items-center gap-2",
                    h2 { class: "card-title", "Filter consistency metrics" }
                    MetricsPlotGlossary {}
                }
                Chi2Plot { replay: replay.clone(), x_axis_unit }
                SeparationPlot { replay: replay.clone(), x_axis_unit }
                LogLikelihoodPlot { replay, x_axis_unit }
            }
        }
    }
}

#[component]
fn Chi2Plot(replay: Vec<KfStep>, x_axis_unit: XAxisUnit) -> Element {
    let mut is_mounted = use_signal(|| false);
    #[cfg(target_arch = "wasm32")]
    let mut drawn = use_signal(|| false);

    use_effect(use_reactive!(|(replay, x_axis_unit)| {
        // Drawn client-side only: the server build merely subscribes to the
        // same reactive inputs.
        #[cfg(not(target_arch = "wasm32"))]
        let _ = (replay, x_axis_unit);
        #[cfg(target_arch = "wasm32")]
        {
            if !is_mounted() {
                return;
            }

            let nis: Vec<f64> = replay.iter().map(|s| s.nis).collect();
            let threshold = vec![CHI2_GATE_95; nis.len()];

            let mut plot = Plot::new();
            let mut x_axis = Axis::new().title(Title::from(x_axis_unit.axis_title()));
            match x_values_for_steps(x_axis_unit, &replay) {
                XAxisValues::Numeric(x) => {
                    plot.add_trace(
                        Scatter::new(x.clone(), nis)
                            .name("χ² (NIS)")
                            .mode(Mode::LinesMarkers)
                            .marker(Marker::new().color("#d2422d")),
                    );
                    plot.add_trace(
                        Scatter::new(x, threshold)
                            .name("95% gate (2 d.o.f.)")
                            .mode(Mode::Lines)
                            .line(
                                Line::new()
                                    .dash(plotly::common::DashType::Dash)
                                    .color("#888888"),
                            ),
                    );
                }
                XAxisValues::Date(x) => {
                    x_axis = x_axis.type_(AxisType::Date);
                    plot.add_trace(
                        Scatter::new(x.clone(), nis)
                            .name("χ² (NIS)")
                            .mode(Mode::LinesMarkers)
                            .marker(Marker::new().color("#d2422d")),
                    );
                    plot.add_trace(
                        Scatter::new(x, threshold)
                            .name("95% gate (2 d.o.f.)")
                            .mode(Mode::Lines)
                            .line(
                                Line::new()
                                    .dash(plotly::common::DashType::Dash)
                                    .color("#888888"),
                            ),
                    );
                }
            }

            let layout = Layout::new()
                .height(180)
                .margin(Margin::new().top(10).right(10).bottom(30))
                .x_axis(x_axis)
                .y_axis(Axis::new().title(Title::from("χ²")));
            plot.set_layout(layout);

            spawn(async move {
                if *drawn.peek() {
                    plotly::bindings::react("lineage-chi2-plot", &plot).await;
                } else {
                    plotly::bindings::new_plot("lineage-chi2-plot", &plot).await;
                    drawn.set(true);
                }
            });
        }
    }));

    rsx! {
        div {
            id: "lineage-chi2-plot",
            style: "width: 100%;",
            onmounted: move |_| is_mounted.set(true),
        }
    }
}

/// Adds to `plot` the separation of each observation from its prediction,
/// and the radius of the search region queried for it as a dashed reference:
/// a point above the line lies outside the region the candidate search
/// would have looked in.
#[cfg(target_arch = "wasm32")]
fn add_separation_traces<X>(plot: &mut Plot, x: Vec<X>, replay: &[KfStep])
where
    X: serde::Serialize + Clone + 'static,
{
    let separation: Vec<f64> = replay.iter().map(|s| s.separation_arcsec).collect();
    let radius: Vec<f64> = replay
        .iter()
        .map(|s| s.search_region_radius_arcsec)
        .collect();
    plot.add_trace(
        Scatter::new(x.clone(), separation)
            .name("Distance to prediction")
            .mode(Mode::LinesMarkers)
            .marker(Marker::new().color("#2d7fd2")),
    );
    plot.add_trace(
        Scatter::new(x, radius)
            .name("Search-region radius")
            .mode(Mode::Lines)
            .line(Line::new().color("#888888").dash(DashType::Dash)),
    );
}

#[component]
fn SeparationPlot(replay: Vec<KfStep>, x_axis_unit: XAxisUnit) -> Element {
    let mut is_mounted = use_signal(|| false);
    #[cfg(target_arch = "wasm32")]
    let mut drawn = use_signal(|| false);

    use_effect(use_reactive!(|(replay, x_axis_unit)| {
        // Drawn client-side only: the server build merely subscribes to the
        // same reactive inputs.
        #[cfg(not(target_arch = "wasm32"))]
        let _ = (replay, x_axis_unit);
        #[cfg(target_arch = "wasm32")]
        {
            if !is_mounted() {
                return;
            }

            let mut plot = Plot::new();
            let mut x_axis = Axis::new().title(Title::from(x_axis_unit.axis_title()));
            match x_values_for_steps(x_axis_unit, &replay) {
                XAxisValues::Numeric(x) => add_separation_traces(&mut plot, x, &replay),
                XAxisValues::Date(x) => {
                    x_axis = x_axis.type_(AxisType::Date);
                    add_separation_traces(&mut plot, x, &replay);
                }
            }

            let layout = Layout::new()
                .height(180)
                .margin(Margin::new().top(10).right(10).bottom(30))
                .x_axis(x_axis)
                .y_axis(Axis::new().title(Title::from("Separation (arcsec)")));
            plot.set_layout(layout);

            spawn(async move {
                if *drawn.peek() {
                    plotly::bindings::react("lineage-separation-plot", &plot).await;
                } else {
                    plotly::bindings::new_plot("lineage-separation-plot", &plot).await;
                    drawn.set(true);
                }
            });
        }
    }));

    rsx! {
        div {
            id: "lineage-separation-plot",
            style: "width: 100%;",
            onmounted: move |_| is_mounted.set(true),
        }
    }
}

#[component]
fn LogLikelihoodPlot(replay: Vec<KfStep>, x_axis_unit: XAxisUnit) -> Element {
    let mut is_mounted = use_signal(|| false);
    #[cfg(target_arch = "wasm32")]
    let mut drawn = use_signal(|| false);

    use_effect(use_reactive!(|(replay, x_axis_unit)| {
        // Drawn client-side only: the server build merely subscribes to the
        // same reactive inputs.
        #[cfg(not(target_arch = "wasm32"))]
        let _ = (replay, x_axis_unit);
        #[cfg(target_arch = "wasm32")]
        {
            if !is_mounted() {
                return;
            }

            let mut cumulative = 0.0;
            let cumulative_log_lik: Vec<f64> = replay
                .iter()
                .map(|s| {
                    cumulative += s.log_likelihood;
                    cumulative
                })
                .collect();

            let mut plot = Plot::new();
            let mut x_axis = Axis::new().title(Title::from(x_axis_unit.axis_title()));
            match x_values_for_steps(x_axis_unit, &replay) {
                XAxisValues::Numeric(x) => {
                    plot.add_trace(
                        Scatter::new(x, cumulative_log_lik)
                            .name("Cumulative log-likelihood")
                            .mode(Mode::LinesMarkers)
                            .marker(Marker::new().color("#2dd25d")),
                    );
                }
                XAxisValues::Date(x) => {
                    x_axis = x_axis.type_(AxisType::Date);
                    plot.add_trace(
                        Scatter::new(x, cumulative_log_lik)
                            .name("Cumulative log-likelihood")
                            .mode(Mode::LinesMarkers)
                            .marker(Marker::new().color("#2dd25d")),
                    );
                }
            }

            let layout = Layout::new()
                .height(180)
                .margin(Margin::new().top(10).right(10).bottom(30))
                .x_axis(x_axis)
                .y_axis(Axis::new().title(Title::from("log-likelihood")));
            plot.set_layout(layout);

            spawn(async move {
                if *drawn.peek() {
                    plotly::bindings::react("lineage-loglik-plot", &plot).await;
                } else {
                    plotly::bindings::new_plot("lineage-loglik-plot", &plot).await;
                    drawn.set(true);
                }
            });
        }
    }));

    rsx! {
        div {
            id: "lineage-loglik-plot",
            style: "width: 100%;",
            onmounted: move |_| is_mounted.set(true),
        }
    }
}
