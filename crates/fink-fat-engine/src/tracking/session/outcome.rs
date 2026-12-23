//! What a session reports: per visit ([`VisitOutcome`], [`GateRecord`]) and
//! when it refuses a night ([`NightRefused`]).

use photom::observation_dataset::ObsId;

use crate::{error::EngineError, tracking::BranchCollection};

/// What one [`NightSession::advance_visit`](super::NightSession::advance_visit) call did — cheap counters for a
/// caller's observability (the session itself only logs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisitOutcome {
    /// `false` when the visit's observer state could not be resolved: the
    /// visit was skipped and every lineage carried over unchanged.
    pub observer_resolved: bool,
    /// Lineages that ran the full propagation + gate this visit (passed the
    /// coarse pre-filter and propagated successfully).
    pub n_lineages_gated: usize,
    /// Lineages the pre-filter test was run on: those the
    /// [`NightLineageIndex`](crate::tracking::prefilter::NightLineageIndex) found
    /// near the visit's alerts.
    pub n_lineages_tested: usize,
    /// Live branches after this visit's top-B cap.
    pub n_branches: usize,
}

/// [`NightSession::begin`](super::NightSession::begin) refused to open a night: the error, plus the
/// collection it was given, handed back untouched so a long-lived caller
/// (e.g. a stream consumer) keeps its state.
///
/// Converts into [`EngineError`] (dropping the collection) for callers that
/// just propagate with `?`.
pub struct NightRefused {
    /// Why the night was refused.
    pub error: EngineError,
    /// The collection passed to [`NightSession::begin`](super::NightSession::begin), unchanged (boxed
    /// to keep the `Result` small on the success path).
    pub collection: Box<BranchCollection>,
}

impl std::fmt::Debug for NightRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NightRefused")
            .field("error", &self.error)
            .field("n_branches", &self.collection.branches.len())
            .finish()
    }
}

impl From<NightRefused> for EngineError {
    fn from(refused: NightRefused) -> Self {
        refused.error
    }
}

/// One existing lineage's gate outcome for a single visit — passive
/// diagnostics only (the tracking ignores it). Lets an evaluator measure
/// gate *selectivity*: how many observations passed a lineage's gate and,
/// against ground truth, how many belonged to a different object
/// (contamination). `nights_since_seed` is `current_step −
/// last_real_update_step`, so `== 1` marks the first cross-night
/// association after seeding — the contamination hotspot.
#[derive(Debug, Clone)]
pub struct GateRecord {
    pub lineage_id: u64,
    pub nights_since_seed: usize,
    pub gated_obs_ids: Vec<ObsId>,
}
