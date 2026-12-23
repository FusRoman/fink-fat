//! Structured log events of the night session (target `orchestrate`).

use crate::logging::LogTarget;

/// Structured log events for the per-night lineage orchestration
/// (propagate → search → branch → score → prune). See [`crate::logging`]
/// for the `.emit()` pattern.
pub enum OrchestrateEvent {
    VisitSummary {
        n_visits: usize,
    },
    /// Coarse per-night progress through the visit loop — gated modulo at
    /// the call site so a night with hundreds/thousands of visits never
    /// emits more than ~100 lines.
    VisitProgress {
        visit_index: usize,
        n_visits: usize,
    },
    ObserverResolutionFailed {
        epoch: f64,
    },
    LineagePropagationFailed {
        lineage_id: u64,
    },
    NightPruningSummary {
        n_branches_before_n_scan: usize,
        n_branches_after: usize,
    },
    /// The pre-filter's lineage index was built over a new window (see
    /// [`prefilter`](crate::tracking::prefilter)).
    PrefilterIndexBuilt {
        window_start: f64,
        n_lineages: usize,
        /// Lineages a candidate at every visit (too fast or not finite to
        /// index).
        n_wide: usize,
    },
    /// What the pre-filter's lineage index saved over one night: the
    /// pre-filter ran `n_lineages_tested` times, instead of once per live
    /// lineage per visit (`n_lineage_visits`).
    PrefilterNightSummary {
        n_visits: usize,
        n_index_builds: usize,
        n_lineages_tested: usize,
        n_lineage_visits: usize,
    },
}

crate::impl_log_target!(
    OrchestrateEvent,
    "orchestrate",
    "Per-night orchestration of existing lineages: propagate, search, branch, score, prune",
    [tracing::Level::INFO, tracing::Level::DEBUG]
);

impl OrchestrateEvent {
    pub fn emit(&self) {
        use OrchestrateEvent::*;
        match self {
            VisitSummary { n_visits } => tracing::debug!(
                target: OrchestrateEvent::TARGET, n_visits, "Night split into visits"
            ),
            VisitProgress {
                visit_index,
                n_visits,
            } => tracing::info!(
                target: OrchestrateEvent::TARGET, visit_index, n_visits, "Processing visit"
            ),
            ObserverResolutionFailed { epoch } => tracing::debug!(
                target: OrchestrateEvent::TARGET, epoch, "Failed to resolve observer state for visit, skipping"
            ),
            LineagePropagationFailed { lineage_id } => tracing::debug!(
                target: OrchestrateEvent::TARGET, lineage_id,
                "Lineage filter failed to propagate for search-region construction, carrying lineage over unchanged this visit"
            ),
            NightPruningSummary {
                n_branches_before_n_scan,
                n_branches_after,
            } => tracing::debug!(
                target: OrchestrateEvent::TARGET, n_branches_before_n_scan, n_branches_after, "N-scan pruning summary"
            ),
            PrefilterIndexBuilt {
                window_start,
                n_lineages,
                n_wide,
            } => tracing::debug!(
                target: OrchestrateEvent::TARGET, window_start, n_lineages, n_wide, "Pre-filter lineage index built"
            ),
            PrefilterNightSummary {
                n_visits,
                n_index_builds,
                n_lineages_tested,
                n_lineage_visits,
            } => tracing::info!(
                target: OrchestrateEvent::TARGET, n_visits, n_index_builds, n_lineages_tested, n_lineage_visits,
                "Pre-filter summary"
            ),
        }
    }

    pub fn span() -> tracing::Span {
        tracing::info_span!(target: OrchestrateEvent::TARGET, "Advance branch collection")
    }
}
