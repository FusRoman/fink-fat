# fink-fat

## Description

Tables written by the fink-fat engine (convert, streaming), fink-fat-explorer and fink-fat submit.

## Tables

| Name                                                              | Columns | Comment                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Type       |
| ----------------------------------------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| [public.observations](public.observations.md)                     | 13      | One row per alert (detection) fed to the tracker: its astrometry, photometry and epoch. Written by fink-fat convert (full reload from a parquet) and by the streaming pipeline (live, idempotent inserts). The only store of past alerts in the database, hence WAL-logged.                                                                                                                                                                                 | BASE TABLE |
| [public.archived_trajectories](public.archived_trajectories.md)   | 29      | Closed trajectories: lineages that stopped being propagated (stale purge) but whose association history is kept as a result, with their final MAP Kalman state. Keyed by designation; only ever inserted into between full reloads.                                                                                                                                                                                                                         | BASE TABLE |
| [public.fink_fat_sync_state](public.fink_fat_sync_state.md)       | 12      | Single-row record of the last write of the trajectory tables: a nightly sync of the streaming pipeline (delta or full rewrite), or a convert. Empty until the first one, or until a `fink-fat db resync` requests one.                                                                                                                                                                                                                                      | BASE TABLE |
| [public.orbit_fits](public.orbit_fits.md)                         | 24      | Orbit fits computed by fink-fat-explorer (single lineage on demand, or bulk): Gauss IOD then n-body differential correction (outfit). Append-only history, one row per fit; owned by the explorer, never truncated by a load, no FK to the trajectory tables.                                                                                                                                                                                               | BASE TABLE |
| [public.orbit_fit_failures](public.orbit_fit_failures.md)         | 3       | One row per failed bulk orbit fit (Gauss IOD found no orbit), so that the homepage quality tier can tell a failed branch from one never submitted. Owned by fink-fat-explorer, append-only.                                                                                                                                                                                                                                                                 | BASE TABLE |
| [public.cnd_queries](public.cnd_queries.md)                       | 7       | MPC Check Near-Duplicates (CND) checks of a lineage's observations, on demand or in bulk: one row per check attempt, including those that found nothing. Owned by fink-fat-explorer, append-only.                                                                                                                                                                                                                                                           | BASE TABLE |
| [public.skybot_bulk_jobs](public.skybot_bulk_jobs.md)             | 11      | One row per attempt of the explorer's bulk Skybot sweep (cross-match of every eligible observation with known objects). A partial unique index allows at most one running job.                                                                                                                                                                                                                                                                              | BASE TABLE |
| [public.skybot_obs_status](public.skybot_obs_status.md)           | 6       | One row per observation ever checked by Skybot (bulk sweep or per-lineage search), upserted on obs_id: the single source of truth of Skybot results. Only written on a successful request.                                                                                                                                                                                                                                                                  | BASE TABLE |
| [public.mpc_submissions](public.mpc_submissions.md)               | 16      | Every MPC submission attempt made by fink-fat submit (ADES XML), and the source of truth for what was already submitted. Owned by submit and the explorer's submission dashboard, append-only.                                                                                                                                                                                                                                                              | BASE TABLE |
| [public.branches](public.branches.md)                             | 15      | One row per live branch of the multi-hypothesis tracker: one candidate association history of one tracked object (its lineage), with its score and precomputed observation statistics. A branch_id is never reused and its row never changes, except its two ancestor columns: the streaming pipeline's nightly delta deletes the branches the tracker replaced and inserts the new ones (convert, and `fink-fat db resync`, rewrite the table as a whole). | BASE TABLE |
| [public.kf_bank](public.kf_bank.md)                               | 4       | One row per branch: summary of its Kalman bank (the mixture of (ρ, ρ̇) hypotheses).                                                                                                                                                                                                                                                                                                                                                                          | BASE TABLE |
| [public.branch_observations](public.branch_observations.md)       | 3       | Association history of each branch: one row per observation of its track, in track order.                                                                                                                                                                                                                                                                                                                                                                   | BASE TABLE |
| [public.hypotheses](public.hypotheses.md)                         | 5       | One row per hypothesis of each branch's Kalman bank: one (ρ, ρ̇) mode of the Gaussian mixture.                                                                                                                                                                                                                                                                                                                                                               | BASE TABLE |
| [public.kf_state](public.kf_state.md)                             | 21      | One row per hypothesis: its Kalman state in attributable coordinates (α, δ, α̇, δ̇, ρ, ρ̇), covariance and the dynamical family of the implied orbit.                                                                                                                                                                                                                                                                                                          | BASE TABLE |
| [public.branch_best_state](public.branch_best_state.md)           | 18      | One row per branch: copy of the state of its best hypothesis (largest log_weight), denormalized so the explorer homepage reads one row per branch instead of probing hypotheses and kf_state. Covariance and Kalman gain are left out.                                                                                                                                                                                                                      | BASE TABLE |
| [public.lineage_status](public.lineage_status.md)                 | 8       | Lifecycle of every lineage present in the trajectory tables (branches.lineage_designation): its class and whether it is tracked or in the trash. Mirrors the engine; written by every sync of the streaming pipeline and by every convert, never by hand (see lineage_admin_commands).                                                                                                                                                                      | BASE TABLE |
| [public.lineage_admin_commands](public.lineage_admin_commands.md) | 8       | Queue of admin commands on trashed lineages. Inserted by an admin; read by the streaming pipeline when it opens a night (pending: outcome NULL, in id order), applied by the engine, and completed by the sync that publishes the night, in the same transaction. A command is applied once: the engine also remembers the commands it applied until a sync recorded them.                                                                                  | BASE TABLE |
| [public.night_summary](public.night_summary.md)                   | 14      | One row per night published by the streaming pipeline: what happened during it. Written once, by the sync that publishes the night (in its transaction); a row already there is never overwritten. Nights tracked in batch (fink-fat track) have no row.                                                                                                                                                                                                    | BASE TABLE |
| [public.night_lineage_updates](public.night_lineage_updates.md)   | 4       | The lineages a night extended or seeded, one row per (night, lineage), written with the night's night_summary row. Only lineages still tracked when the night closed: a branch extended then pruned the same night leaves no row.                                                                                                                                                                                                                           | BASE TABLE |
| [public.lineage_overview](public.lineage_overview.md)             | 12      | One row per lineage of the trajectory tables (active or trashed): its best branch and the figures the lineage lists sort on, with its lifecycle. Derived from branches and lineage_status, recomputed in the transaction of every sync of the streaming pipeline and of every convert (a row is only rewritten when it changes); never written by hand.                                                                                                     | BASE TABLE |

## Stored procedures and functions

| Name                       | ReturnType | Arguments            | Type     |
| -------------------------- | ---------- | -------------------- | -------- |
| public.fink_fat_ranked_llr | float8     | llr double precision | FUNCTION |

## Relations

```mermaid
erDiagram

"public.kf_bank" |o--|| "public.branches" : "FOREIGN KEY (branch_id) REFERENCES branches(branch_id)"
"public.branch_observations" }o--|| "public.observations" : "FOREIGN KEY (obs_id) REFERENCES observations(id)"
"public.branch_observations" }o--|| "public.branches" : "FOREIGN KEY (branch_id) REFERENCES branches(branch_id)"
"public.hypotheses" }o--|| "public.branches" : "FOREIGN KEY (branch_id) REFERENCES branches(branch_id)"
"public.kf_state" |o--|| "public.hypotheses" : "FOREIGN KEY (hypothesis_id) REFERENCES hypotheses(hypothesis_id)"
"public.branch_best_state" |o--|| "public.branches" : "FOREIGN KEY (branch_id) REFERENCES branches(branch_id)"
"public.night_lineage_updates" }o--|| "public.night_summary" : "FOREIGN KEY (night_id) REFERENCES night_summary(night_id) ON DELETE CASCADE"
"public.orbit_fits" }o--o| "public.branches" : "by value, no FK"
"public.orbit_fit_failures" }o--|| "public.branches" : "by value, no FK"
"public.cnd_queries" }o--o| "public.branches" : "by value, no FK"
"public.skybot_obs_status" }o--o| "public.branches" : "by value, no FK"
"public.skybot_obs_status" |o--|| "public.observations" : "by value, no FK"
"public.mpc_submissions" }o--o| "public.branches" : "by value, no FK"

"public.observations" {
  bigint id "Source identifier: ZTF candid or LSST diaSourceId. fink-fat's processing key: primary key, referenced by branch_observations.obs_id."
  bigint night_id "Observing night of the alert. Batch input: relative night index of the input parquet; streaming: MJD of the Rubin dayObs. Do not mix both in one database."
  text object_id "Object identifier Fink indexes its alerts by: ZTF objectId or LSST diaObjectId (as text). The bridge to Fink only (portal links, cutouts, reverse search), never a processing key."
  double_precision magnitude "Apparent magnitude (AB for LSST)."
  double_precision mag_err "1-σ magnitude uncertainty."
  smallint filter "Numeric filter code (LSST: u g r i z y = 0 … 5; ZTF: 1 = g, 2 = r, 3 = i)."
  text mpc_code_obs "MPC observatory code of the observer (I41 for ZTF, X05 for Rubin)."
  double_precision ra "Right ascension, rad (ICRF)."
  double_precision ra_err "1-σ error on the right-ascension coordinate α (on-sky error / cos δ), rad."
  double_precision dec "Declination, rad (ICRF)."
  double_precision dec_err "1-σ declination error, rad."
  double_precision mjd_tt "Exposure mid-point, MJD TT."
  text survey "Survey of the alert: ZTF or LSST. Set by the writer: the streaming pipeline from its configuration, fink-fat convert from mpc_code_obs."
}
"public.archived_trajectories" {
  text designation "Designation of the branch the trajectory was archived from. Primary key."
  bigint lineage_id "Lineage the trajectory came from."
  bigint__ track_ids "Observation ids of the trajectory (observations.id), in track order."
  double_precision cumulative_llr "Cumulative log-likelihood ratio at archiving time."
  bigint n_real_updates "Number of real observations the trajectory associated."
  bigint last_real_update_step "Night step of the last real update: where the arc actually ends."
  bigint archived_at_step "Night step at which the lineage was archived."
  double_precision absolute_magnitude_estimate "Absolute magnitude H estimate at archiving time; NULL if never updated."
  integer absolute_magnitude_sample_count "Number of observations behind absolute_magnitude_estimate."
  double_precision ra "Right ascension α of the attributable state, rad (equatorial J2000)."
  double_precision dec "Declination δ of the attributable state, rad."
  double_precision ra_dot "Rate of α, rad/day."
  double_precision dec_dot "Rate of δ, rad/day."
  double_precision rho "Topocentric range ρ, AU."
  double_precision rho_dot "Topocentric range rate, AU/day."
  double_precision__ covariance "6×6 state covariance in attributable space (α, δ, α̇, δ̇, ρ, ρ̇), row-major, 36 values."
  double_precision epoch "Epoch of the state, MJD TT."
  double_precision r_obs_x "Heliocentric observer position x at epoch, AU (ecliptic J2000)."
  double_precision r_obs_y "Heliocentric observer position y at epoch, AU (ecliptic J2000)."
  double_precision r_obs_z "Heliocentric observer position z at epoch, AU (ecliptic J2000)."
  double_precision v_obs_x "Heliocentric observer velocity x at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_y "Heliocentric observer velocity y at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_z "Heliocentric observer velocity z at epoch, AU/day (ecliptic J2000)."
  double_precision universal_anomaly "Last universal anomaly of the two-body propagation (warm start of the next solve); NULL before the first propagation."
  double_precision__ kalman_gain "6×2 Kalman gain of the last update, row-major, 12 values; NULL before the first update."
  double_precision nis_ema "Exponential moving average of the normalized innovation squared, driving the fading-memory inflation; NULL before the first update."
  text dynamic_family "Dynamical family of the two-body orbit implied by the state (e.g. MBA, NEO, Jupiter trojan, Centaur, TNO; Unknown when the state does not convert to a bound orbit)."
  double_precision semi_major_axis "Semi-major axis of that orbit, AU (0 when Unknown)."
  double_precision eccentricity "Eccentricity of that orbit (0 when Unknown)."
}
"public.fink_fat_sync_state" {
  boolean singleton "Always TRUE: makes the table hold at most one row."
  bigint last_synced_night "Last night (MJD of its dayObs) whose trajectories were synced; NULL after a convert, which has no notion of a synced night."
  timestamp_with_time_zone synced_at "When that write committed."
  bigint sync_generation "Incremented by every write of the trajectory tables, in the same transaction: readers compare it to notice new data."
  boolean resync_requested "Set by `fink-fat db resync`: the next sync of the streaming pipeline rewrites every row of the trajectory tables instead of applying a delta, then clears it."
  bigint n_branches "Rows of `branches` after that write."
  bigint n_lineages "Distinct lineages among those branches."
  bigint n_archived "Rows of `archived_trajectories` after that write."
  uuid run_id "Tracking run (random UUID drawn when the engine started from an empty storage) whose branches the trajectory tables hold. NULL until a run writes them, or after a convert of a snapshot older than run ids: the next sync then adopts its run."
  bigint next_branch_id "Next branch id the engine would hand out after that write. A sync from the same run with a lower value comes from an older snapshot, and is refused."
  bigint next_lineage_id "Next lineage id the engine would hand out after that write (see next_branch_id)."
  boolean reset_requested "Set by `fink-fat db adopt-run`: if the next sync comes from another run (or an older snapshot), it resets the engine tables to that run instead of refusing; cleared by every write."
}
"public.orbit_fits" {
  bigint id "Identifier of the fit."
  text lineage_designation "Lineage fitted (branches.lineage_designation, by value)."
  bigint branch_id "Branch fitted (branches.branch_id, by value); NULL for rows written before per-branch fits existed, or once the engine tables were reset to another run (`fink-fat db adopt-run`)."
  timestamp_with_time_zone fitted_at "When the fit was stored."
  bigint__ observation_ids "Observations submitted to the fit (observations.id), before outlier rejection."
  integer n_observations_used "Observations kept by the fit after outlier rejection."
  text error_model "Astrometric error model used to weight the observations."
  text fit_method "differential_correction for a converged least-squares fit; otherwise the IOD-only fallback (the bulk fit keeps the Gauss solution when the correction diverges)."
  jsonb fit_params "Full fit parameters, as JSON (to reload a past configuration)."
  double_precision reference_epoch "Epoch of the elements, MJD."
  double_precision semi_major_axis "Equinoctial a: semi-major axis, AU."
  double_precision eccentricity_sin_lon "Equinoctial h = e·sin(Ω + ω)."
  double_precision eccentricity_cos_lon "Equinoctial k = e·cos(Ω + ω)."
  double_precision tan_half_incl_sin_node "Equinoctial p = tan(i/2)·sin Ω."
  double_precision tan_half_incl_cos_node "Equinoctial q = tan(i/2)·cos Ω."
  double_precision mean_longitude "Equinoctial λ = Ω + ω + M, rad."
  double_precision__ covariance "6×6 covariance of the equinoctial elements, row-major, 36 values."
  double_precision normalised_rms "Normalized RMS of the astrometric residuals."
  integer total_newton_iterations "Iterations of the differential correction."
  integer num_measurements "Scalar measurements used (two per observation)."
  boolean converged "Whether the differential correction converged."
  jsonb keplerian "Keplerian elements of the fitted orbit, as JSON."
  jsonb delta_vs_previous_fit "Comparison with the previous fit of the lineage, as JSON; NULL for bulk fits."
  jsonb residuals "Per-observation residuals, as JSON."
}
"public.orbit_fit_failures" {
  bigint id "Identifier of the attempt."
  bigint branch_id "Branch whose fit failed (branches.branch_id, by value)."
  timestamp_with_time_zone attempted_at "When the attempt failed."
}
"public.cnd_queries" {
  bigint id "Identifier of the check."
  text lineage_designation "Lineage checked (branches.lineage_designation, by value)."
  bigint branch_id "Branch checked (branches.branch_id, by value); NULL for older rows, or once the engine tables were reset to another run (`fink-fat db adopt-run`)."
  timestamp_with_time_zone queried_at "When the check ran."
  double_precision time_separation_s "Time tolerance of the near-duplicate search, seconds."
  double_precision angle_separation_arcsec "Angular tolerance of the near-duplicate search, arcsec."
  jsonb hits "Observations with at least one MPC near-duplicate, as a JSON array of CndHit ([] when none)."
}
"public.skybot_bulk_jobs" {
  bigint id "Identifier of the job."
  text status "running, done, failed, killed or interrupted."
  double_precision radius_arcsec "Search radius around each observation, arcsec."
  timestamp_with_time_zone started_at "When the job started."
  timestamp_with_time_zone finished_at "When it ended; NULL while running."
  bigint total_observations "Eligible observations in the whole dataset (population-wide progress)."
  bigint processed_observations "Eligible observations ever checked (resumed jobs start from the previous count)."
  bigint matched_observations "Of those, observations matched to a known object."
  boolean kill_requested "Set by the UI to ask the running job to stop."
  text error "Error message of a failed job."
  text__ logs "Milestone log lines of the job (start, resume, kill, end)."
}
"public.skybot_obs_status" {
  bigint obs_id "Observation checked (observations.id, by value). Primary key."
  text lineage_designation "Lineage the observation was checked for."
  bigint branch_id "Branch the observation was checked for (branches.branch_id, by value); NULL once the engine tables were reset to another run (`fink-fat db adopt-run`)."
  timestamp_with_time_zone checked_at "When it was last checked."
  double_precision radius_arcsec "Search radius, arcsec."
  jsonb hits "Known objects found, as a JSON array of SkybotHit ([] when none)."
}
"public.mpc_submissions" {
  bigint id "Identifier of the attempt."
  text lineage_designation "Lineage submitted (branches.lineage_designation, by value)."
  bigint branch_id "Branch submitted (branches.branch_id, by value); NULL once the engine tables were reset to another run (`fink-fat db adopt-run`)."
  text trk_sub "Tracklet identifier (ADES trkSub) sent to the MPC."
  text endpoint "test (submit_xml_test) or production (submit_xml)."
  text submission_id "Acknowledgement id returned by the MPC; NULL if the POST failed."
  bigint__ observation_ids "Observations submitted (observations.id, by value); GIN-indexed for the duplicate check."
  text xml "Full ADES payload sent, for audit."
  text ack_message "Acknowledgement message returned by the MPC."
  text ac2_email "Contact email the MPC acknowledgement was sent to."
  timestamp_with_time_zone submitted_at "When the submission was sent."
  text verdict "pending, accepted, rejected or error; refreshed from the explorer's submission dashboard."
  timestamp_with_time_zone verdict_checked_at "When the verdict was last refreshed."
  jsonb verdict_detail "Raw status payload behind the verdict, as JSON."
  jsonb wamo_detail "Per-observation processing status from MPC WAMO, as JSON (production submissions only)."
  timestamp_with_time_zone wamo_checked_at "When wamo_detail was last refreshed."
}
"public.branches" {
  bigint branch_id "Stable identifier of the branch, never reused (engine id counters are persisted)."
  bigint lineage_id "Lineage (tracked object) the branch belongs to: sibling branches share it and compete in top-B pruning."
  bigint parent_branch_id "branch_id of the branch this one was spawned from."
  bigint ancestor_at_scan_horizon "branch_id of the ancestor anchoring the current N-scan pruning window."
  bigint ancestor_creation_step "Night step at which that ancestor was created (decides when the N-scan horizon rolls forward)."
  bigint last_real_update_step "Night step of the last real (non-null) observation update."
  bigint n_real_updates "Number of real observations the branch associated."
  double_precision cumulative_llr "Cumulative log-likelihood ratio of the track against the clutter background: the branch score."
  text lineage_designation "Human-readable, stable identifier of the lineage (shared by its branches); the key used by the explorer pages and by the explorer/submit tables."
  text designation "Human-readable identifier unique to this branch."
  double_precision arc_length_days "Time span between the first and last observation of the track, days."
  bigint n_nights "Number of distinct nights among the track's observations."
  double_precision median_inter_night_dt_days "Median gap between consecutive observed nights (each night at its earliest observation), days; NULL for a single-night track."
  bigint n_observations "Number of observations in the track (as COUNT over branch_observations ⋈ observations)."
  bigint well_sampled_nights "Number of nights with at least two observations of the track."
}
"public.kf_bank" {
  bigint branch_id FK "The branch (FK to branches)."
  bigint n_steps "Number of observation steps the bank processed (drives the hypothesis-cap schedule)."
  double_precision absolute_magnitude_estimate "Running estimate of the absolute magnitude H (with H-G phase correction); NULL before the first real observation."
  integer absolute_magnitude_sample_count "Number of observations folded into absolute_magnitude_estimate."
}
"public.branch_observations" {
  bigint branch_id FK "The branch (FK to branches)."
  integer position "Rank of the observation in the track, from 0."
  bigint obs_id FK "The observation (FK to observations.id)."
}
"public.hypotheses" {
  bigint hypothesis_id "Identifier of the row, allocated sequentially at load time (not stable across loads)."
  bigint branch_id FK "The branch (FK to branches)."
  bigint local_hyp_id "Stable identifier of the hypothesis within its bank."
  double_precision log_weight "Log of the hypothesis' posterior weight in the mixture."
  double_precision__ recent_log_liks "Log-likelihoods of the most recent updates (sliding window), used by the smoothed hypothesis pruning."
}
"public.kf_state" {
  bigint hypothesis_id FK "The hypothesis (FK to hypotheses)."
  double_precision ra "Right ascension α of the attributable state, rad (equatorial J2000)."
  double_precision dec "Declination δ of the attributable state, rad."
  double_precision ra_dot "Rate of α, rad/day."
  double_precision dec_dot "Rate of δ, rad/day."
  double_precision rho "Topocentric range ρ, AU."
  double_precision rho_dot "Topocentric range rate, AU/day."
  double_precision__ covariance "6×6 state covariance in attributable space (α, δ, α̇, δ̇, ρ, ρ̇), row-major, 36 values."
  double_precision epoch "Epoch of the state, MJD TT."
  double_precision r_obs_x "Heliocentric observer position x at epoch, AU (ecliptic J2000)."
  double_precision r_obs_y "Heliocentric observer position y at epoch, AU (ecliptic J2000)."
  double_precision r_obs_z "Heliocentric observer position z at epoch, AU (ecliptic J2000)."
  double_precision v_obs_x "Heliocentric observer velocity x at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_y "Heliocentric observer velocity y at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_z "Heliocentric observer velocity z at epoch, AU/day (ecliptic J2000)."
  double_precision universal_anomaly "Last universal anomaly of the two-body propagation (warm start of the next solve); NULL before the first propagation."
  double_precision__ kalman_gain "6×2 Kalman gain of the last update, row-major, 12 values; NULL before the first update."
  double_precision nis_ema "Exponential moving average of the normalized innovation squared, driving the fading-memory inflation; NULL before the first update."
  text dynamic_family "Dynamical family of the two-body orbit implied by the state (e.g. MBA, NEO, Jupiter trojan, Centaur, TNO; Unknown when the state does not convert to a bound orbit)."
  double_precision semi_major_axis "Semi-major axis of that orbit, AU (0 when Unknown)."
  double_precision eccentricity "Eccentricity of that orbit (0 when Unknown)."
}
"public.branch_best_state" {
  bigint branch_id FK "The branch (FK to branches)."
  bigint hypothesis_id "Its best hypothesis (hypotheses.hypothesis_id of the same load)."
  text dynamic_family "Dynamical family of the two-body orbit implied by the state (e.g. MBA, NEO, Jupiter trojan, Centaur, TNO; Unknown when the state does not convert to a bound orbit)."
  double_precision semi_major_axis "Semi-major axis of that orbit, AU (0 when Unknown)."
  double_precision eccentricity "Eccentricity of that orbit (0 when Unknown)."
  double_precision ra "Right ascension α of the attributable state, rad (equatorial J2000)."
  double_precision dec "Declination δ of the attributable state, rad."
  double_precision ra_dot "Rate of α, rad/day."
  double_precision dec_dot "Rate of δ, rad/day."
  double_precision rho "Topocentric range ρ, AU."
  double_precision rho_dot "Topocentric range rate, AU/day."
  double_precision epoch "Epoch of the state, MJD TT."
  double_precision r_obs_x "Heliocentric observer position x at epoch, AU (ecliptic J2000)."
  double_precision r_obs_y "Heliocentric observer position y at epoch, AU (ecliptic J2000)."
  double_precision r_obs_z "Heliocentric observer position z at epoch, AU (ecliptic J2000)."
  double_precision v_obs_x "Heliocentric observer velocity x at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_y "Heliocentric observer velocity y at epoch, AU/day (ecliptic J2000)."
  double_precision v_obs_z "Heliocentric observer velocity z at epoch, AU/day (ecliptic J2000)."
}
"public.lineage_status" {
  text lineage_designation "Lineage (branches.lineage_designation, by value)."
  bigint lineage_id "Engine id of the lineage (branches.lineage_id); unique within a tracking run only."
  text status "active: tracked by the engine. trashed: stale and protected, out of tracking until an admin deletes (archives) or reactivates it; its branches stay in the trajectory tables."
  text class "seed: never extended since its founding pair. protected: at least the configured real updates and nights (engine configuration, lifecycle section); a stale protected lineage goes to the trash instead of being dropped. young: everything else. Seeds and young lineages are archived or discarded by the engine when stale."
  bigint trashed_at_night "Night (MJD of its dayObs) the lineage went to the trash; NULL when active, or when the night was advanced without a name."
  text trash_reason "Why the engine judged it stale: stale_low_llr (coasted max_lineage_lifetime_nights with its score at or below stale_llr_floor), stale_hard_age (coasted hard_stale_nights). NULL when active."
  boolean reactivated "Whether an admin ever reactivated the lineage out of the trash."
  bigint reactivated_at_night "Night (MJD of its dayObs) of the last reactivation; its staleness age counts from there. NULL when never reactivated, or when the night was advanced without a name."
}
"public.lineage_admin_commands" {
  bigint id "Command identifier, assigned by the database: commands are applied in id order."
  text lineage_designation "Lineage targeted (lineage_status.lineage_designation, by value)."
  text action "delete: archive the trashed lineage (archived_trajectories) and drop it from the trash and the trajectory tables. reactivate: track it again, its staleness age counted from the reactivation; it goes back to the trash if it goes stale again."
  timestamp_with_time_zone requested_at "When the command was queued."
  text outcome "What applying it did: deleted, reactivated, or not_in_trash (no trashed lineage with this designation: unknown, tracked, or already taken out by an earlier command). NULL while pending."
  bigint applied_at_night "Night (MJD of its dayObs) at whose opening the engine applied it; NULL while pending, or when the night was advanced without a name."
  timestamp_with_time_zone recorded_at "When its outcome was written; NULL while pending."
  text note "Free text written by the admin who queued the command (why it was queued); NULL when none. At most 500 characters."
}
"public.night_summary" {
  bigint night_id "The night (MJD of its dayObs), as observations.night_id."
  bigint n_received "Alerts received while the night was open, plus those rejected while no night was open just before it. The sum of the six fates below. An alert redelivered by the source after a restart of the pipeline is counted once."
  bigint n_accepted "Alerts accepted into the night (the night's rows of observations)."
  bigint n_rejected_no_object "Alerts without a diaObjectId (associated with a known solar-system object), out of scope."
  bigint n_rejected_cut "Alerts failing a quality cut (stream configuration)."
  bigint n_rejected_unconvertible "Alerts that could not be converted into an observation (bad flux, coordinates, band...)."
  bigint n_rejected_duplicate "Alerts with a diaSourceId already accepted during the night."
  bigint n_late "Alerts of a night already closed, received while this one was open."
  bigint n_visits "Visits advanced by the engine during the night."
  bigint n_lineages_updated "Lineages that existed before the night and were extended by one of its observations (night_lineage_updates rows with is_new false)."
  bigint n_new_lineages "Lineages seeded by the night's discovery (night_lineage_updates rows with is_new true)."
  bigint n_trashed "Protected lineages moved to the trash when the night closed (lineage_status)."
  bigint n_reactivated "Trashed lineages reactivated by an admin command when the night opened (lineage_admin_commands)."
  timestamp_with_time_zone synced_at "When the row was written."
}
"public.night_lineage_updates" {
  bigint night_id FK "The night (night_summary.night_id, MJD of its dayObs)."
  bigint lineage_id "Engine id of the lineage (branches.lineage_id); unique within a tracking run only."
  text lineage_designation "Lineage (branches.lineage_designation, by value: the lineage may since have been archived)."
  boolean is_new "true: seeded by the night's discovery. false: existed before and extended by an observation of the night."
}
"public.lineage_overview" {
  text lineage_designation "Lineage (branches.lineage_designation)."
  bigint lineage_id "Engine id of the lineage (lineage_status.lineage_id); unique within a tracking run only."
  bigint best_branch_id "The lineage's best branch (branches.branch_id): the first by fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC."
  double_precision cumulative_llr "The best branch's fink_fat_ranked_llr(cumulative_llr): its score, 0 when not finite."
  bigint n_real_updates "The best branch's branches.n_real_updates."
  double_precision arc_length_days "The best branch's branches.arc_length_days."
  bigint n_nights "The best branch's branches.n_nights."
  double_precision median_inter_night_dt_days "The best branch's branches.median_inter_night_dt_days; NULL with fewer than two nights."
  bigint n_observations "The best branch's branches.n_observations."
  bigint well_sampled_nights "The best branch's branches.well_sampled_nights."
  text class "lineage_status.class."
  text status "lineage_status.status."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
