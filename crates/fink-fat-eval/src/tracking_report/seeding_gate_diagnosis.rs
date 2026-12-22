//! Diagnoses *why* a trackable-but-`NeverTouched` ground-truth object never
//! seeded a lineage.
//!
//! [`crate::tracking_report::object_outcome`] tells us an object was never
//! touched by any branch; it doesn't say why. For a trackable object (one
//! that did have >= 2 observations within a single night at some point —
//! see [`GoldTrajectoryTracker::is_trackable`]), the diagnosis proceeds in
//! three stages, each explaining a distinct failure mechanism of
//! `fink_fat_engine::seeding`:
//!
//! 1. **Pairwise gate check** — does the object's own same-night pair
//!    violate one of [`IntraNightConfig`]'s thresholds: `max_dt` and
//!    `max_angular_speed` of the widest pass, `max_mag_difference`, or the
//!    `min_span` a tracklet needs?
//! 2. **Claimed-then-pruned check** — was one of the object's own
//!    observations consumed by an *existing* lineage's speculative
//!    extension that was itself pruned before the end of that night (see
//!    `fink_fat_engine::topocentric_kf::branching::BranchCollection::last_night_consumed_then_pruned_ids`)?
//!    If so, the observation was excluded from that night's seeding pool
//!    without ever appearing in any surviving branch.
//! 3. **Intra-night linking check** — replay the real
//!    [`IntraNightLinker::link_night`] on that night's observations and
//!    check whether one of its tracklets holds both observations. The
//!    linker assigns each detection to one track, so a gate-valid pair can
//!    still lose to a competing track.
//!
//! An object whose tracklet does form was lost later: no tracklet of its
//! within the inter-night window, or its chain failed the orbit
//! determination.

use ahash::AHashSet;
use photom::{
    NightId, TrajId,
    observation_dataset::{ObsDataset, ObsId, observation::Observation},
};

use fink_fat_engine::seeding::intra_night::{IntraNightConfig, IntraNightLinker};

use crate::{obs_truth::ObsTrajLookup, tracking_report::gold_trajectory::GoldTrajectoryTracker};

/// Why a trackable object never seeded a lineage — mutually exclusive,
/// checked in this order (the first that applies wins, since each
/// successive stage assumes the previous ones didn't already explain it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateFailure {
    /// `dt` is above the `max_dt` of every pass.
    Temporal,
    /// The angular speed is above the `max_angular_speed` of every pass.
    Kinematic,
    /// `|mag_a - mag_b| > max_mag_difference`.
    Photometric,
    /// The object's detections of that night span less than `min_span`:
    /// they link, but are too short to be a tracklet.
    TooShort,
    /// The pairwise gates accept this pair, but one of its two observations
    /// was claimed by an existing lineage's candidate extension that was
    /// later pruned the same night — see the module doc's stage 2.
    ClaimedByPrunedCandidate,
    /// The pairwise gates accept this pair and neither observation was
    /// claimed-then-pruned, but replaying the intra-night linker on that
    /// night's observations puts them in no common tracklet — consistent
    /// with a competing track having taken one of them. See the module
    /// doc's stage 3.
    LostToIntraNightLinking,
    /// The tracklet forms: the object was lost to the inter-night search or
    /// to the orbit determination of its chain.
    LostAfterTracklet,
}

impl GateFailure {
    pub fn label(self) -> &'static str {
        match self {
            GateFailure::Temporal => "temporal gate (max_dt)",
            GateFailure::Kinematic => "kinematic gate (max_angular_speed)",
            GateFailure::Photometric => "photometric gate (max_mag_difference)",
            GateFailure::TooShort => "tracklet too short (min_span)",
            GateFailure::ClaimedByPrunedCandidate => "claimed by an existing lineage, then pruned",
            GateFailure::LostToIntraNightLinking => "lost to intra-night linking competition",
            GateFailure::LostAfterTracklet => "tracklet formed, lost inter-night or at IOD",
        }
    }

    pub fn all() -> [GateFailure; 7] {
        [
            GateFailure::Temporal,
            GateFailure::Kinematic,
            GateFailure::Photometric,
            GateFailure::TooShort,
            GateFailure::ClaimedByPrunedCandidate,
            GateFailure::LostToIntraNightLinking,
            GateFailure::LostAfterTracklet,
        ]
    }
}

/// One object's diagnosed same-night pairwise gate check, using its first
/// two observations (chronological) on the night it had its best same-night
/// observation count.
///
/// Only the first two observations of that night are checked against the
/// gates: the linker's pairwise gates only apply to a track's first link,
/// exactly matching a 2-detections/night object. For an object with >= 3
/// same-night detections, the linker gates later detections against the
/// track's fit — this diagnostic doesn't replicate that path, so its
/// stage-1 verdict for such objects is a proxy, not a guarantee.
pub struct GateDiagnosisRecord {
    pub traj_id: TrajId,
    pub night_id: NightId,
    pub dt_days: f64,
    pub angular_speed_rad_per_day: f64,
    pub mag_diff: f64,
    pub failure: GateFailure,
}

/// Run the diagnosis for every trajectory id in `never_touched`. Skips
/// trajectories whose best same-night observation count is < 2 (shouldn't
/// happen for genuinely trackable objects) or whose recorded night has no
/// observations of that object in `obs_dataset` (defensive).
///
/// `consumed_then_pruned_ids` is the cumulative union, over every night
/// processed so far, of
/// `BranchCollection::last_night_consumed_then_pruned_ids` — see stage 2 in
/// the module doc.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_never_touched_gating(
    never_touched: &[TrajId],
    obs_dataset: &ObsDataset,
    ground_truth: &ObsTrajLookup,
    gold_tracker: &GoldTrajectoryTracker,
    night_ids: &[NightId],
    linker: &IntraNightLinker,
    consumed_then_pruned_ids: &AHashSet<ObsId>,
) -> Vec<GateDiagnosisRecord> {
    let config = linker.config();
    let (max_dt, max_angular_speed) = widest_gates(config);
    never_touched
        .iter()
        .filter_map(|traj_id| {
            let step = gold_tracker.best_same_night_step(traj_id)?;
            let night_id = *night_ids.get(step)?;
            let night_obs: Vec<&Observation> =
                obs_dataset.iter_night_observations(&night_id)?.collect();

            let mut obs_tonight: Vec<&Observation> = night_obs
                .iter()
                .copied()
                .filter(|obs| ground_truth.traj_of(*obs.id()) == Some(traj_id))
                .collect();
            if obs_tonight.len() < 2 {
                return None;
            }
            obs_tonight.sort_unstable_by(|a, b| a.mjd_tt().total_cmp(&b.mjd_tt()));

            let (a, b) = (obs_tonight[0], obs_tonight[1]);
            let night_span = obs_tonight[obs_tonight.len() - 1].mjd_tt() - a.mjd_tt();
            let dt = b.mjd_tt() - a.mjd_tt();
            if dt <= 0.0 {
                return None;
            }
            let angular_speed = a.equ_coord().angular_separation(b.equ_coord()) / dt;
            let mag_diff = (a.photometry().magnitude - b.photometry().magnitude).abs();

            // Stage 1: pairwise gates.
            let failure = if dt > max_dt {
                GateFailure::Temporal
            } else if angular_speed > max_angular_speed {
                GateFailure::Kinematic
            } else if mag_diff > config.max_mag_difference {
                GateFailure::Photometric
            } else if night_span < config.min_span {
                GateFailure::TooShort
            // Stage 2: claimed by an existing lineage's candidate, then pruned.
            } else if consumed_then_pruned_ids.contains(a.id())
                || consumed_then_pruned_ids.contains(b.id())
            {
                GateFailure::ClaimedByPrunedCandidate
            } else {
                // Stage 3: replay the intra-night linker on the full
                // night. Approximation of the true leftovers (it doesn't
                // exclude observations consumed by continuing lineages
                // before seeding ran), so this is a harder test than
                // reality — a tracklet that still forms here would
                // certainly have formed on the true, smaller set too.
                let tracklets = linker.link_night(night_id, &night_obs).tracklets;
                let together = tracklets.iter().any(|t| {
                    let has = |id: &ObsId| t.detections.iter().any(|d| d.id() == id);
                    has(a.id()) && has(b.id())
                });
                if together {
                    GateFailure::LostAfterTracklet
                } else {
                    GateFailure::LostToIntraNightLinking
                }
            };

            Some(GateDiagnosisRecord {
                traj_id: traj_id.clone(),
                night_id,
                dt_days: dt,
                angular_speed_rad_per_day: angular_speed,
                mag_diff,
                failure,
            })
        })
        .collect()
}

/// The widest `max_dt` and `max_angular_speed` of the passes of `config`:
/// a pair outside both is linked by no pass.
fn widest_gates(config: &IntraNightConfig) -> (f64, f64) {
    let first = &config.first_pass;
    match &config.second_pass {
        Some(second) => (
            first.max_dt.max(second.max_dt),
            first.max_angular_speed.max(second.max_angular_speed),
        ),
        None => (first.max_dt, first.max_angular_speed),
    }
}

/// Count, for each [`GateFailure`] variant, how many diagnosed records fell
/// into it. Mutually exclusive (see [`GateFailure`]'s doc), so these counts
/// sum to `records.len()`.
pub fn count_by_failure(records: &[GateDiagnosisRecord]) -> Vec<(&'static str, usize)> {
    GateFailure::all()
        .into_iter()
        .map(|failure| {
            let count = records.iter().filter(|r| r.failure == failure).count();
            (failure.label(), count)
        })
        .collect()
}
