use dioxus::prelude::*;

#[cfg(target_arch = "wasm32")]
use plotly::{
    common::{Fill, HoverInfo, Line, Marker, Mode, Title},
    layout::{Axis, AxisType, Layout, Margin},
    Plot, Scatter,
};

use super::kf_replay::KfStep;
use super::rho_evolution_plot_glossary::RhoEvolutionPlotGlossary;
use super::x_axis::XAxisUnit;
#[cfg(target_arch = "wasm32")]
use super::x_axis::{x_values_for_steps, XAxisValues};

/// Evolution of the posterior topocentric range ρ and range-rate ρ̇ of the
/// lineage filter as real observations are absorbed, each drawn as a curve
/// inside its ±1σ band from the filter's posterior covariance.
#[component]
pub fn RhoEvolutionPlot(replay: Vec<KfStep>, x_axis_unit: XAxisUnit) -> Element {
    rsx! {
        div { class: "card bg-base-100 shadow-sm flex-1",
            div { class: "card-body gap-4",
                div { class: "flex items-center gap-2",
                    h2 { class: "card-title", "ρ / ρ̇ evolution" }
                    RhoEvolutionPlotGlossary {}
                }
                RangeComponentPlot {
                    replay: replay.clone(),
                    x_axis_unit,
                    component: RangeComponent::Rho,
                }
                RangeComponentPlot { replay, x_axis_unit, component: RangeComponent::RhoDot }
            }
        }
    }
}

/// Which range component of the posterior state a [`RangeComponentPlot`]
/// draws. Carries every per-component constant (values, colours, titles,
/// element id) so both plots share one drawing routine.
#[derive(Clone, Copy, PartialEq)]
enum RangeComponent {
    /// Topocentric range ρ, in AU.
    Rho,
    /// Topocentric range-rate ρ̇, in AU/day.
    RhoDot,
}

impl RangeComponent {
    /// The id of the `div` the plot is drawn into.
    fn element_id(self) -> &'static str {
        match self {
            RangeComponent::Rho => "lineage-rho-plot",
            RangeComponent::RhoDot => "lineage-rho-dot-plot",
        }
    }

    /// The posterior value and its 1σ uncertainty at one replay step.
    #[cfg(target_arch = "wasm32")]
    fn value_and_sigma(self, step: &KfStep) -> (f64, f64) {
        match self {
            RangeComponent::Rho => (step.posterior_rho_au, step.sigma_rho_au),
            RangeComponent::RhoDot => (
                step.posterior_rho_dot_au_per_day,
                step.sigma_rho_dot_au_per_day,
            ),
        }
    }

    /// The legend name of the central curve.
    #[cfg(target_arch = "wasm32")]
    fn trace_name(self) -> &'static str {
        match self {
            RangeComponent::Rho => "ρ (posterior)",
            RangeComponent::RhoDot => "ρ̇ (posterior)",
        }
    }

    /// The y-axis title, with its unit.
    #[cfg(target_arch = "wasm32")]
    fn y_axis_title(self) -> &'static str {
        match self {
            RangeComponent::Rho => "ρ (AU)",
            RangeComponent::RhoDot => "ρ̇ (AU/day)",
        }
    }

    /// The colour of the central curve.
    #[cfg(target_arch = "wasm32")]
    fn line_color(self) -> &'static str {
        match self {
            RangeComponent::Rho => "#8d2dd2",
            RangeComponent::RhoDot => "#d2642d",
        }
    }

    /// The translucent fill of the ±1σ band, the line colour at low alpha.
    #[cfg(target_arch = "wasm32")]
    fn band_color(self) -> &'static str {
        match self {
            RangeComponent::Rho => "rgba(141, 45, 210, 0.2)",
            RangeComponent::RhoDot => "rgba(210, 100, 45, 0.2)",
        }
    }
}

/// One range component of the posterior state against the shared x-axis:
/// its value as a line with markers, inside a shaded ±1σ band.
#[component]
fn RangeComponentPlot(
    replay: Vec<KfStep>,
    x_axis_unit: XAxisUnit,
    component: RangeComponent,
) -> Element {
    let mut is_mounted = use_signal(|| false);
    #[cfg(target_arch = "wasm32")]
    let mut drawn = use_signal(|| false);

    use_effect(use_reactive!(|(replay, x_axis_unit, component)| {
        // Drawn client-side only: the server build merely subscribes to the
        // same reactive inputs.
        #[cfg(not(target_arch = "wasm32"))]
        let _ = (replay, x_axis_unit, component);
        #[cfg(target_arch = "wasm32")]
        {
            if !is_mounted() {
                return;
            }

            let mut plot = Plot::new();
            let mut x_axis = Axis::new().title(Title::from(x_axis_unit.axis_title()));
            match x_values_for_steps(x_axis_unit, &replay) {
                XAxisValues::Numeric(x) => add_band_traces(&mut plot, x, &replay, component),
                XAxisValues::Date(x) => {
                    x_axis = x_axis.type_(AxisType::Date);
                    add_band_traces(&mut plot, x, &replay, component);
                }
            }

            plot.set_layout(
                Layout::new()
                    .height(200)
                    .margin(Margin::new().top(10).right(10).bottom(30))
                    .show_legend(false)
                    .x_axis(x_axis)
                    .y_axis(Axis::new().title(Title::from(component.y_axis_title()))),
            );

            let element_id = component.element_id();
            spawn(async move {
                if *drawn.peek() {
                    plotly::bindings::react(element_id, &plot).await;
                } else {
                    plotly::bindings::new_plot(element_id, &plot).await;
                    drawn.set(true);
                }
            });
        }
    }));

    rsx! {
        div {
            id: component.element_id(),
            style: "width: 100%;",
            onmounted: move |_| is_mounted.set(true),
        }
    }
}

/// Adds to `plot` the three traces of a value-with-band curve: the lower
/// bound (an invisible line), the upper bound (filled down to the lower
/// bound, which draws the band) and the central value on top.
#[cfg(target_arch = "wasm32")]
fn add_band_traces<X>(plot: &mut Plot, x: Vec<X>, replay: &[KfStep], component: RangeComponent)
where
    X: serde::Serialize + Clone + 'static,
{
    let (values, sigmas): (Vec<f64>, Vec<f64>) = replay
        .iter()
        .map(|step| component.value_and_sigma(step))
        .unzip();
    let lower: Vec<f64> = values.iter().zip(&sigmas).map(|(v, s)| v - s).collect();
    let upper: Vec<f64> = values.iter().zip(&sigmas).map(|(v, s)| v + s).collect();

    plot.add_trace(
        Scatter::new(x.clone(), lower)
            .mode(Mode::Lines)
            .line(Line::new().width(0.0))
            .hover_info(HoverInfo::Skip),
    );
    plot.add_trace(
        Scatter::new(x.clone(), upper)
            .mode(Mode::Lines)
            .line(Line::new().width(0.0))
            .fill(Fill::ToNextY)
            .fill_color(component.band_color())
            .hover_info(HoverInfo::Skip),
    );
    plot.add_trace(
        Scatter::new(x, values)
            .name(component.trace_name())
            .mode(Mode::LinesMarkers)
            .marker(Marker::new().color(component.line_color()))
            .line(Line::new().color(component.line_color())),
    );
}
