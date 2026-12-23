# Changelog

All notable changes to this project will be documented in this file.

This project follows the principles of [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

#### Orbit fitting (`fink-fat-orbit`, new crate)
- Orbit fitting shared by the engine and the explorer, on observations from
  any number of datasets: astrometric error preparation (error-model floor,
  then batch correction), observer geometry kept over a window of nights,
  Gauss initial orbit determination, differential correction, and Gauss then
  correction with a fallback on the Gauss orbit.

#### Seeding (`fink-fat-engine`)
- Intra-night linking (`seeding::intra_night`): a chronological sweep one
  exposure at a time, links shared by linear assignment, a second pass for
  fast movers ranked by a link likelihood ratio, full tracklets of every
  detection. Configured by the new `seeding.intra_night` section.
- Link-prior file: the likelihood tables of the intra-night linking, versioned,
  read at start-up (`seeding.intra_night.prior_file`, `fink_fat_io::link_prior`)
  and made from a simulation by the new `fink-fat-eval` binary
  `link_prior_calibrate`.
- Tracklet store (`seeding::store`): the seeding's window of recent nights
  of tracklets, with their sky index, their link state and the links waiting
  to become three-night chains. It is the seeding's only persistent state
  (`seeding::SeedingState`, carried by `BranchCollection`).
- Inter-night search (`seeding::inter_night`): each tracklet of the window
  is searched against the night being closed, band of distances by band:
  candidates selected by a disk or by a tube around the image of the band,
  the band's closest approach from a third-order Lagrange model (no
  propagation), then a two-body fit through the four tracklet ends, kept on
  its normalized χ. A first pass searches 1–100 au; a causal second pass
  searches 0.05–1 au for the seeds the first one has not linked. Configured
  by the new `seeding.inter_night` section.
- Orbit determination of the chains (`seeding::iod`): each chain of three
  nights completed tonight gets a Gauss orbit (`fink-fat-orbit`, Rubin error
  model by default); orbits with a normalized RMS above 1 are dropped, and a
  tracklet shared by two chains goes to the one of lower RMS. Configured by
  the new `seeding.iod` section.
- Lineage filter (`topocentric_kf::lineage_filter::LineageFilter`): one
  topocentric Kalman filter per branch, with its association history and
  its absolute-magnitude estimate; its events go to the new log target
  `lineage_filter`. `lineage_filter::from_orbit::filter_from_orbit` starts
  it from an orbit: at the first detection of the chain, with a loose
  diagonal prior (`seeding.iod.lineage_prior`), updated by every other
  detection of the chain through the tracking's own predict and update.
- `tests/reconstruction.rs`: new baseline for the three-night seeding
  (4330/4414 observations in the best branches, 4377 with the grid
  seeding, purity still 100%): the gap is seeding latency at the start of
  the arcs and short or single-detection nights. The test now prints, for
  each incomplete trajectory, its missing observations night by night and
  whether another branch, an archived lineage or nothing holds them.
- `tests/sql_convert.rs`: the ZTF case tracks the shared 20-night fixture
  window instead of one night, since one night no longer starts a lineage;
  the one-night LSST case checks the survey parsing of `observations` only.
- `tests/storage_crash_safety.rs`: the two `track` runs of the torn-archive
  test start at the shared fixture window (`FIRST_NIGHT`), the second one
  running to the fixture's end, and set
  `advance_params.hard_stale_nights` through the environment: the
  fixture's well-scored lineages are otherwise never archived before its
  end.
- Tests that need archived trajectories (`storage_crash_safety`,
  `stream_resume`, the V3 migration test of `stream_sql`) share
  `common::HARD_STALE_NIGHTS` (3), through
  `common::stream::archiving_engine_config` for the stream tests.
- Tests that need branches after a few nights (`stream_sql`'s delta repair,
  empty delta and convert-then-delta tests, `sync_readers`' open reader
  test) run at least up to the night the first lineages start
  (`common::NIGHTS_TO_FIRST_LINEAGES`): two or three nights no longer start
  any.
- `seeding::iod::fit_arc`: the Gauss fit of one arc as the seeding fits a
  chain (error model, batch correction, RMS cut), for the evaluation tools.
- `SeedingState::close_night` and `SeedingContext`: the seeding of one night
  in one call (intra-night linking, inter-night search, orbit determination,
  window eviction), and its read-only context built once at start-up.
  `fink_fat_io::seeding::context` builds the context from the configuration
  and the link-prior file it names.
- `tests/seeding_discovery.rs`: three nights of a synthetic object give its
  orbit, and one lineage, on the night that completes the chain; on a later
  night, the lineage filter predicts, searches, gates and extends the
  lineage, and its snapshot gives it back.
- `lineage_filter::from_arc::filter_from_first_nights`: the filter of an
  already-known arc, started from the Gauss orbit of its first three nights
  as the night loop starts it. Used by `fink-fat-eval`'s `mot_analysis` and
  the explorer's replay. `IodConfig::build_error_model` builds the seeding's
  error model from its configuration.
- `LineageFilter::normalized_innovation_squared`: the $d^2$ the gate tests,
  before any update.

### Changed

- **One measurement model for the Kalman filter** (`fink-fat-engine`):
  - The innovation covariance is `S = H P Hᵀ + R_eff`, with
    `R_eff = R + σ_model²·I`. `R` holds the alert's own errors and
    `σ_model` is the new key `kalman.model_noise` (an angle, default 0). It
    replaces an implicit floor on `det(S)` (1e-20 rad⁴, an effective σ of
    2–6″) that acted as an undeclared model noise. The regularization of
    `S` is now purely relative.
  - Each detection is gated once, on its own innovation, in the candidate
    search. The same innovation serves the likelihood of the cascade and
    the LLR, and the Kalman update (`PredictedFilter::branch_with_innovation`,
    `Branch::from_update`). Previously the gate and the ranking used a
    search covariance built from the nominal `obs_noise`, while the update
    gated again on a different `S`. The search region (`obs_noise`) now only
    sets the cone, regularized like `S` and including `σ_model`.
  - The angular variance floor of `P` (`min_angular_variance_ratio`) keeps
    following the alert's own `R`.
  - The light time is computed by one fixed point (`kalman::light_time`),
    shared by the prediction and the initialization from an orbit.
  - Calibration: `mot_analysis` (fink-fat-eval) now reports the NIS of the
    true associations against χ²(2). On the simulated LSST alerts it follows
    χ²(2) with `model_noise = 0` and `q0 = 1e-13`. The reference
    configurations now use these values and gate at the 99.999 % χ²(2)
    quantile (`gate_chi2: 23.03`, was 100). On the smoke bench (10 % of the
    objects, 83 nights), versus the previous model: 79 % fewer foreign
    detections, 77 % fewer permuted lineages, purity 99.06 → 99.80 %, and
    the share of observable objects tracked unchanged (84.86 → 84.88 %).
  - API: `KalmanFilter::innovation`, `PredictedFilter::search_region`,
    `predictive_likelihood` and `find_candidates` take the `KalmanConfig`;
    `CandidateMatch` carries its `Innovation`.
- **`fink-fat-eval` reads the alerts like the stream**: the binaries take
  `--stream-config` (a replay source) and `--truth` (`diaSourceId`,
  `ObjID`) instead of `--alerts` and `--config`. The alerts are read and
  converted by `fink-fat-stream` and `photom::io::lsst_alert`, and the truth
  gives the trajectory of each alert.
- **Engine modules reorganized** (`fink-fat-engine`): `topocentric_kf` is
  split into `kalman`, `ephemeris` and `tracking`.
  - `kalman` is the topocentric Kalman filter on its own: `KalmanFilter`
    (formerly `KFState`) owns its state and borrows nothing. The tuning
    (`KalmanConfig`) and the observer's state (`kalman::Observer`) are passed
    to `predict` and `update`, so the filter can follow one asteroid outside
    the engine. The innovation (`Innovation`: residual, `S`, `d²`) is
    computed once and serves both the gate and the update.
  - `tracking` is the multi-hypothesis tracking, laid out in the order the
    data flows: `visit`, `prefilter`, `association` (one lineage × one
    visit: region, candidates, cascade, score), `session` (the visit loop
    and the close), `pruning`, `discovery`.
  - `Branch`, `LineageFilter`, `BranchCollection` and `NightSession` no
    longer carry lifetimes. The snapshot loads without a `KalmanContext`
    (`fink_fat_io::snapshot::load(path)`), and its layout is unchanged
    (`SNAPSHOT_VERSION` 7).
  - The visit's observer comes through the `VisitEphemeris` trait
    (`SiteEphemeris` in production), so the visit loop runs offline in
    tests.
  - Removed: the whole-collection pruning passes (`cap_top_b_per_lineage`,
    `apply_n_scan_pruning`, `purge_stale_lineages`), which only the tests
    used; the per-lineage passes are unchanged.
- **Per-lineage storage during a night** (`NightSession`): the live branches
  are held lineage by lineage (`tracking::session::slots`). A visit rewrites
  only the lineages that branched instead of moving and regrouping the whole
  live set, and the end-of-night N-scan and stale purge run lineage by
  lineage, in parallel. Each branch's pre-filter path is stored with it.
- **Pre-filter predicted, not extrapolated** (`branching::prefilter`, new):
  the night is cut into windows of `advance_params.prefilter_window_days`
  (default 1 h). When a window opens, each branch's filter is predicted
  (two-body, covariance included) at its end, and its sky position between
  that knot and the previous one follows a cubic Hermite curve. The test
  reaches the branch's whole search region instead of a fixed block of
  cells. It replaces a straight-line extrapolation from the filter's last
  update, which lost observations a median of 45 arcsec away after a median
  of 22.8 days without an update. More observations are linked: the results
  change.
- **Pre-filter index**: a visit no longer runs the pre-filter on every live
  lineage. A `NightLineageIndex` maps each HEALPix cell to the lineages
  whose path may reach it during the window; it returns every lineage the
  test could let through, so the index alone changes no result, and the
  night's time no longer grows with the dormant lineages. A lineage whose
  search region exceeds `advance_params.prefilter_wide_radius_rad` (default
  1°) is tested at every visit. `VisitOutcome::n_lineages_tested` and a
  per-night `Pre-filter summary` log line report it.
- **Pruning rules for one lineage** (`branching::pruning`):
  `cap_one_lineage`, `n_scan_one_lineage` and `purge_one_lineage`, shared by
  the whole-collection passes. The cap and N-scan rules are generic over the
  new `PrunableBranch` trait, so they are tested on plain values.
- **API**: `NightSession::branches()` is replaced by
  `NightSession::n_branches()` and `NightSession::n_lineages()`.
  `orchestrate::PrefilterAnchor` and `orchestrate::compute_prefilter_anchors`
  are removed; `orchestrate::lineage_might_be_in_visit` takes a
  `prefilter::PrefilterPath`, built by `orchestrate::prefilter_path` from
  knots given by `orchestrate::stored_knot` and `orchestrate::predicted_knot`.
  `orchestrate::resolve_observer_state` is public. New
  `HealpixBinner::cone_cells_into` and `HealpixBinner::local_cell_radius`.
- **HEALPix cone searches** (`HealpixBinner`): a cone whose edge crosses
  the latitude where HEALPix cells are square (~22.9°) is recentered on it
  and widened by the shift before reaching cdshealpix, whose 0.7.3 release
  rejects such a cone in debug builds. The cells returned still cover the
  requested cone.
- **Discovery of new lineages**: the leftovers of a night go through the new
  seeding; a lineage starts only from a three-night chain with a good orbit,
  no longer from every intra-night pair with a grid of `(ρ, ρ̇)` hypotheses.
  With no night id, a night seeds nothing (a warning is logged).
- **API**: `BranchCollection::advance_one_night` and `NightSession::close`
  take the `SeedingContext`; `close` no longer takes the dataset and the
  HEALPix binner. `fink_fat_stream::LiveNight::begin` and `Driver::new` take
  the `SeedingContext` too.
- **One Kalman filter per branch**: `Branch` carries a `LineageFilter`
  (`branch.filter`) instead of a `KFBank` (`branch.bank`). The MHT itself
  (per-visit branching, null branch, LLR, top-B, N-scan, purge) is
  unchanged. The LLR's $L(z)$ is the filter's predictive likelihood, and
  the search region is the ellipse of its predicted Gaussian.
- **Gate**: the `gate_chi2` gate now applies to every extension. The bank
  protected its `min_hypotheses` best hypotheses from it, so a lineage of
  one hypothesis was never gated out.
- **Configuration**: the `kfbank_config` section becomes `lineage_filter`
  (`LineageFilterConfig`), with its three keys `gate_chi2`,
  `search_region_chi2` and `slope_parameter_g`. A configuration that still
  has `kfbank_config` is refused (unknown key). Environment overrides follow
  (`FINK_FAT__LINEAGE_FILTER__GATE_CHI2`).
- **Search region** (`topocentric_kf::search_region`, formerly
  `kalman_bank::ellipse_region_finder`): one Gaussian, `SearchRegion`
  holding its `SkyGaussian` prediction and the cone radius.
  `RadiusStrategy` keeps `Covariance` (formerly `MixtureCovariance`) and
  `Clamped`; the log target `ellipse_region` becomes `search_region`.
- **Sky index** (`sky_index`, formerly `spacetime_bucket`): the HEALPix index
  of a visit's alerts, without its time dimension; the log target
  `spacetime_bucket` becomes `sky_index`.
- **API**: `find_candidates_for_bank` becomes `find_candidates`;
  `BankCandidates` and `BankSearchResult` become `LineageCandidates` and
  `LineageSearchResult`. `KFState::sky_covariance` and
  `KFState::to_equ_coord` can no longer fail. `TrajectoryRows::build` and
  `build_for` (`fink-fat-sql`) can no longer fail.
  `Branch::from_seed_orbit` takes the started filter;
  `Branch::from_observation` returns the filter's `Rejection` on failure.
  `GateRecord` loses its hypothesis counts.
- **Database: migration V7** (`V7__single_kalman_state.sql`): `kf_state` is
  keyed by `branch_id`, one row per branch, and absorbs the update count and
  absolute-magnitude estimate of `kf_bank`; `hypotheses`, `kf_bank` and
  `branch_best_state` are dropped, and so is the `kalman_gain` column of
  `kf_state` and `archived_trajectories`. Existing rows are carried over
  (each branch keeps its best hypothesis). The trajectory tables are now
  `branches`, `branch_observations` and `kf_state`. The parquet export of
  `fink-fat convert` follows the same layout.

- **Snapshot format 7**: the snapshot holds the seeding state and the
  branches' single filters, without the Kalman gain of the last update. An
  older snapshot is refused with a message; the run starts again from an
  empty storage. The archive log (`archived_trajectories.rkyvlog`) has no
  format header: one written by an older version cannot be read and must
  be removed with the snapshot. `BranchCollection::from_snapshot` returns a `Result`
  (`SnapshotError::Seeding` for an inconsistent seeding state).

- Outfit 6 and photom 1.2 (photom 1.3 for `model_errors_applied`, from a
  local checkout until it is published).

#### Explorer (`fink-fat-explorer`)
- The lineage page's Kalman replay runs the lineage filter: started from the
  Gauss orbit of the lineage's first three nights, as the seeding does, then
  predicted, scored and updated with the engine's own calls. Its χ² is the
  NIS before the update (the gate's statistic), the separation plot shows
  the search-region radius, and the ρ / ρ̇ plots draw one curve inside its
  ±1σ band. The Hypotheses tab and the navbar's hypothesis counter are gone.
- Lineage fits go through `fink-fat-orbit`. The single-lineage fit no longer
  runs a second correction to recover its residuals: the correction returns
  them. Outfit 6's Gauss parameters replace `IODParams`; the form is
  unchanged.

### Removed

- **Configuration**: the `pairs` and `triplets` sections. A configuration
  that still has them is refused (unknown key); the intra-night thresholds
  are now in `seeding.intra_night`.
- The pair seeding: `seeding::pairs`, `seeding::triplets`,
  `seeding::tracklet_linker`, `kalman_bank::from_seeds`, and the
  `SeedingEvent` and `BankBuildEvent` log events.
- `fink-fat-eval`: the `seed_to_bank_analysis` binary and the
  `seed_bank_report` module (a bank per intra-night pair no longer exists).
  Its ground-truth lookup moves to `obs_truth`, its chart primitives to
  `charts`. The never-touched diagnosis of `tracking_analysis` replays the
  new intra-night linking.
- `fink-fat-eval`: `mot_analysis` starts each studied lineage from the
  Gauss orbit of its first three nights (`from_arc`), no longer from a grid
  bank on its first pair; its hypothesis counts are gone from its dumps,
  whose `bank_config` field becomes `filter_config`.
  `tracking_analysis` drops the metrics of the mixture (effective sample
  size, hypotheses per branch, excessive-radius hypotheses) and the
  `bank_population` module; the error-box metrics are now
  `error_box_radius_arcsec` and `predicted_error_box_radius_arcsec`, the
  contamination origin is split by staleness instead of bank width, and the
  gate selectivity loses its split by bank width.
  `candidate_filters::FilterContext` takes the lineage filter; a filter is
  confident after `CONFIDENT_MIN_REAL_UPDATES` (5) real updates.
- `Branch::seed`, `Branch::from_observation_diag` and, in `fink-fat-sql`,
  `best_hypothesis_index`.
- **The Kalman filter bank** (`topocentric_kf::kalman_bank`: `KFBank`,
  hypotheses, admissible-region seed grid, top-k selection, mixture search
  region), the pair initialisation (`pairs_state`, `single_kalman::init`,
  `init_kf_state`) and their log targets `bank`, `seed_grid` and `init`.
- **Configuration**: the `seeding_grid_config`, `merge_params` and
  `time_binner_width` keys, and `advance_params.top_k`,
  `advance_params.max_search_cones` and `advance_params.cone_half_arcsec`.
  A configuration that still has them is refused (unknown key).
- The multi-cone search (`find_candidates_multi_region`), the fragment
  linkage that was never called by the night loop (`branching::merge`), and
  the time binners of the alert index.
- `FinkFatError`, the error variants no code constructed, and
  `KFState.kalman_gain`.
- `fink-fat-sql`: `KfBankRow`, `HypothesisRow`, `BranchBestStateRow`,
  `hypothesis_id` and `SqlError::HypothesisIdOverflow`.
- `fink-fat-eval`: the bank tools `kalman_full_traj_eval`,
  `kalman_single_traj_eval`, `kf_calibrate` and `helio_kf_update`, their
  modules (`kalman_traj`, `kalman_traj_plots`, `kf_calibration`,
  `trajectory_processing`, `reporting`, `parquet_export`,
  `ground_truth_state`) and their options `--steps-parquet-out` and
  `--summary-parquet-out`; the fragment-linkage
  shadow study of `tracking_analysis`; `seed_arc`, moved to the engine
  (`lineage_filter::from_arc`). Its shared helpers move to
  `geometry_cache` and `stats`.

## [1.2.0] - 2026-12-08

Version 1.2 prepares the public opening of Fink-FAT. LSST alerts now carry
their true Fink object identifier, so links to Fink and cutouts work. The
engine is pure, and a new crate does all of its I/O. The nightly database
sync writes only what changed. Long, well-observed lineages no longer
disappear: the tracker moves them to a trash that admins review. The explorer
has a night-by-night calendar and splits into a public read-only instance and
a private admin instance.

Upgrading from 1.1 is not in place. The production database must be recreated
from scratch, and the tracker's storage started again: snapshots and journals
written by 1.1 are refused.

### Added

#### Tracking engine (`fink-fat-engine`)
- Lineage classes: `seed`, `young` and `protected`. A lineage is protected
  once it has at least 6 real updates over at least 2 nights; both thresholds
  are set in the new `lifecycle` section of the engine configuration.
- Lineage trash: a protected lineage judged stale is no longer archived or
  dropped. It leaves tracking and is kept whole in a trash, with the reason
  (score too low for too long, or `hard_stale_nights` reached). Seeds and
  young lineages keep the automatic behaviour.
- Admin commands on trashed lineages, applied at the opening of a night:
  `Delete` archives the lineage, and `Reactivate` puts it back into tracking,
  its staleness counted from the reactivation; a reactivated lineage that goes
  stale again returns to the trash. Each command is applied exactly once, and
  its outcome is kept until it is recorded in the database.
- A per-night report (`NightReport`): the lineages extended or created during
  the night, and the counts of trashed and reactivated lineages.
- A tracking-run identifier (`RunId`), stored in the snapshot, which lets the
  database refuse the sync of another run.
- One definition of a lineage's best branch (`best_branch`): highest
  cumulative log-likelihood ratio, a non-finite score counting as 0, then
  smallest `branch_id`. The SQL function `fink_fat_ranked_llr` applies the
  same rule.
- A per-branch count of the distinct nights with a real update (`n_nights`).

#### I/O crate (`fink-fat-io`)
- New crate holding every I/O of the engine:
  - the snapshot (memory-mapped read, atomic write);
  - the append-only framed logs and the archive of closed trajectories;
  - the configuration file with its `FINK_FAT__` environment overrides;
  - the JPL ephemeris and the UT1 data (download, cache, retries);
  - the log files.

#### Shared types (`fink-fat-types`)
- New crate of domain types without I/O, usable by the explorer's web client:
  - `LineageClass`;
  - the trash vocabulary: `StaleReason`, `AdminAction` and `CommandOutcome`;
  - the MPC submission quality tier `QualityTier`, shared by
    `fink-fat submit` and the explorer.

#### Command-line interface (`fink-fat`)
- `fink-fat db resync`: ask the stream to rewrite every row of the trajectory
  tables at its next night close or start-up, instead of applying a delta.
- `fink-fat db adopt-run`: accept a tracking run other than the one the
  database holds. At the next sync, the engine tables are reset to the new run,
  its whole archive is read back from the archive log, and the explorer's
  history is detached from the old branch ids and kept by designation.

#### Real-time pipeline (`fink-fat-stream`)
- Mandatory `survey` key in the stream configuration. Only `LSST` is accepted.
- The `diaObjectId` of each alert is decoded and stored as the Fink object
  identifier. An alert whose `diaObjectId` is 0 or null, which is a source of
  an already known solar-system object, is rejected at ingestion and counted
  in `n_no_dia_object`.
- Pending admin commands are read from `lineage_admin_commands` when a night
  opens and applied before its first visit. Their outcomes are written back by
  that night's sync. When Postgres cannot be reached, they are read again at
  the next opening.
- Per-night alert counters that survive a crash: received, accepted, and each
  rejection reason (no object, quality cut, unconvertible, duplicate, late).
  Each rejected alert is now recorded in the journal.
- Alerts redelivered by the source after a restart are recognised and
  dropped (`n_redelivered`), instead of being counted as duplicates.
- Log events `admin command applied` (INFO, one per command) and
  `pending admin commands not read` (WARN).

#### Database (`fink-fat-sql`)
- Migration `V2__observations_survey`:
  - new column `observations.survey` (`ZTF` or `LSST`);
  - `observations.object_id` now holds the Fink object key (ZTF `objectId`,
    LSST `diaObjectId`).
- Migration `V3__incremental_sync`:
  - the trajectory tables are now managed by migrations;
  - `fink_fat_sync_state` records the sync generation, the run identity and
    the resync or reset requests.
- Migration `V4__lineage_lifecycle`: `lineage_status`, the class and trash
  status of each lineage, and `lineage_admin_commands`, the queue and
  history of admin commands.
- Migration `V5__night_tables`:
  - `night_summary`, one row per published night with its alert counts;
  - `night_lineage_updates`, the lineages a night extended or created;
  - `lineage_overview`, one row per lineage with its best branch and its
    sortable key numbers;
  - the function `fink_fat_ranked_llr`.
- Migration `V6__lineage_commands_ui`:
  - a free-text `note` on admin commands, at most 500 characters;
  - at most one pending command per lineage.
- The generated schema documentation is now tracked by git and linted by
  `tbls` in CI.

#### Web explorer (`fink-fat-explorer`)
- Public and admin instances of the same binary, chosen by `EXPLORER_ACCESS`
  (`public` by default):
  - the public instance only reads, through `READONLY_DATABASE_URL`, and is
    rate-limited per client;
  - its server functions that write or call the MPC or SkyBoT answer 403, and
    their controls are hidden;
  - the bulk-job and MPC-submission pages show "Admin only";
  - an orbit fit can still be run, but its result is not saved, and at most
    two fits run at a time.
- Nights homepage (`/?night=<night_id>`):
  - a calendar of the published nights, colored by the number of alerts
    received;
  - a panel for each night, with its counters and the lineages it extended or
    created;
  - the list of the latest nights.
- New routes: `/population` and `/population/3d` for the population views,
  and `/lineages` for the lineage table. A navigation bar is shared by every
  page.
- "Latest night only" switch on the population views and the lineage table.
- Lineage-class filter, applied to the (a, e) plot, the 3D view and the
  table. Seeds and young lineages are hidden by default, and the (a, e) plot
  only downloads the classes it shows.
- Trash page `/trash`: the trashed lineages, paginated. On the admin
  instance:
  - selecting lineages, then reactivating or archiving them with a note;
  - archiving asks to type a confirmation;
  - a Commands tab lists the pending commands and the history.
- Lineage page:
  - lifecycle badges (class, in the trash, reactivated, command pending);
  - on the admin instance, the reactivate and archive actions and the
    lineage's commands;
  - an archived lineage shows an "Archived lineage" card instead of an error.
- Status filter on `/lineages`: all, active, or in the trash.

#### Deployment (`ff-ops`, `deploy/`)
- Admin explorer instance `app-admin`, reachable only through
  `ff-ops tunnel admin` (`localhost:8081`), with its own cache volume and
  health check. `ff-ops tunnel` accepts `--port`.
- Read-only Postgres role for the public explorer, created by
  `ff-ops deploy db`, with the new required secret `EXPLORER_RO_PASSWORD`.

### Changed
- **Breaking:** the nightly sync writes only the difference between the
  database and the engine: created, removed and mutated branches. The previous
  approach rebuilt the trajectory tables in a staging schema and swapped them
  in under an exclusive lock. The new sync runs in one transaction with row
  locks only, so the explorer never waits for it nor sees half of a sync. The
  trajectory tables, `archived_trajectories` and `fink_fat_sync_state` are now
  `LOGGED`.
- **Breaking:** a sync from another tracking run, or from an older snapshot of
  the same run, is refused and logged as an ERROR until `fink-fat db
  adopt-run`.
- **Breaking:** snapshot format 4 (trash, pending command outcomes and night
  reports, run identifier). Snapshots of any other format are refused.
- **Breaking:** the format version of the journal and of the outbox is part
  of their file name (`night_journal.v3.rkyvlog`, `sql_outbox.v2.rkyvlog`).
  A journal of an older format must be closed by the version that wrote it.
- **Breaking:** the migration `V2__observations_survey` adds a mandatory
  column to `observations` and therefore only applies to an empty table.
- `hypothesis_id` is now derived from the branch (`branch_id × 2¹⁶` + rank in
  the bank), so a branch's rows are the same whether they come from a delta,
  a full rewrite or `convert`.
- `fink-fat convert --format sql` empties the loaded tables with a single
  `TRUNCATE` instead of dropping and recreating them, and records the run of
  the snapshot it loads.
- The engine no longer does any I/O: it encodes and decodes its state as
  bytes, parses its configuration and the UT1 data from text, and receives
  the ephemeris already loaded. `EphemState::new` no longer panics.
  `clippy.toml` forbids file, network, environment, clock and sleep calls in
  the engine.
- `fink-fat submit` computes the quality tier from the precomputed columns of
  the lineage's best branch, with the same queries as the explorer, instead of
  loading an index of the whole database.
- The explorer's in-memory snapshot now reads each lineage's class and trash
  status. It is rebuilt when `sync_generation` or the explorer's own tables
  change; it no longer watches the physical files of the `branches` table,
  which the incremental sync keeps.
- The explorer's observation table shows two columns: the source identifier,
  and the object identifier, which links to Fink. The public reverse-search
  API (`/api/v1/alerts/{object_id}/lineages`) looks alerts up by the true
  Fink object key.
- The explorer's "← Back to home" bars are replaced by the navigation bar,
  and the lineage page has a breadcrumb.

### Removed
- The staging-and-swap night sync, `SwapRetryPolicy`, and the stream
  configuration keys `database.swap_retries` and `database.swap_retry_delay`.
- The reading and upgrade of the snapshot formats 0 to 3.
- The explorer's heuristic that guessed an LSST object identifier from the
  first source of each night.
- The `ureq`, `directories` and `tracing-appender` dependencies of the engine.

### Fixed
- The `object_id` of LSST observations held the `diaSourceId`, so links to
  Fink returned "object not found", and cutouts only worked through a
  heuristic.
- The "View ADES XML" modal of the submission dashboard showed, copied and
  downloaded the XML of the first row opened in the tab, whatever row was
  clicked next.
- The lineage page's ADES export modal kept the result of a previous export.
- After a crash during the write of a batch, the archive was reopened without
  cutting its torn tail, so the next batches were lost when reading it back.
- `archived_trajectories` was `UNLOGGED` and lost its rows after a Postgres
  crash.
- `fink-fat submit` and the explorer computed the quality tier with different
  queries and could disagree.
- The best-branch query of the ADES export did not rank a NaN score last as
  documented, and had no tie-break.
- The orbit-fit page linked every observation to the ZTF Fink portal.
- The "All / Active / Archived" selector of the lineage table was not
  connected to anything; it is now the status filter.

### Security
- On the public explorer, database writes and calls to the MPC and SkyBoT are
  no longer available. They are refused server-side with a 403, and the
  database role of that instance is read-only.

## [1.1.0] - 2026-12-02

Version 1.1 puts Fink-FAT in production: the engine gains the commands an
operator needs to check a configuration and manage the database schema, and
`ff-ops` now deploys, updates, migrates, restores and repairs the production
instance on OpenStack.

### Added

#### Command-line interface (`fink-fat`)
- `fink-fat config check --engine <file> --stream <file> [--json]`: validate
  engine and stream configuration files with the production loaders, without
  running anything (the Kafka consumer properties are built exactly as the
  consumer would, without contacting anything nor needing the password), and
  list the engine parameters that take their default.
- `fink-fat db status [--json]`: report the applied and pending schema
  migrations, and the conflicts that would make a migration refuse to run;
  read-only, it creates nothing.
- `fink-fat db migrate`: apply the pending migrations explicitly.

#### Database (`fink-fat-sql`)
- `schema_status()`: compare the migrations embedded in a binary with those
  applied to a database (applied, pending, and conflicts: divergent content,
  database newer than the binary, migration skipped), without taking a lock.
- `connect()`: a single entry point to open a connection, with an optional
  connection timeout.

#### Tracking engine (`fink-fat-engine`)
- UT1 data kept on disk (`<user cache>/fink_fat/eop2/`): a copy younger than
  a day is used without any network; otherwise the JPL file is downloaded (3
  attempts of 30 s at most) and checked, a truncated or non-EOP2 answer being
  refused; when the JPL cannot be reached, an older copy is used with a
  warning giving its age. A process now starts during a JPL outage as long as
  one copy exists.

#### Deployment (`ff-ops`, `deploy/`)
- Deployment of the production instance: Docker Compose files of the three
  machines (Postgres, the stream, the explorer behind Caddy with a Let's
  Encrypt certificate, pgAdmin), the production configuration, and the
  commands `deploy`, `up` (the whole instance from scratch), `status`
  (services, versions, configuration, disk, schema version, last synced night,
  Kafka failures and backlog, certificate), `logs`, `tunnel pgadmin` and
  `doctor`. Postgres settings are computed from the memory of its VM; Docker
  waits for the data volume at boot; a deployment that changes nothing
  restarts nothing.
- Configuration management: `config edit / diff / push / history / rollback`,
  with the risky parameters announced, a validation by the engine image that
  will run the files (`fink-fat config check`), the last ten deployments kept
  on each machine, and containers recreated when a mounted file changes.
- Updates: `update [--tag]` (plan and diff, checks, then db → compute →
  explorer; a machine that fails its health checks goes back to its previous
  image and files), `rollback [--to <entry>]` and `vm upgrade` (system
  packages, services stopped cleanly and checked after the reboot).
- Database migrations within `update`: the stream is stopped, Postgres shut
  down cleanly, a Cinder snapshot of its volume taken (quota checked first),
  then `fink-fat db migrate` runs all or nothing; on failure the previous
  version is started again. `deploy` and `rollback` refuse an image that does
  not match the database schema.
- `db restore <snapshot>`: a new volume created from the snapshot replaces the
  one in use (kept, renamed), the Heat stacks adopt it, and the version that
  suits the restored schema is started; refused when rows were written since
  the snapshot (unless `--lose-recent-data`); resumes when run again.
- `volume snapshots [--prune]`: the snapshots of this instance's volumes only
  (the project is shared); the three newest pre-migration snapshots of each
  machine are always kept.
- `volume extend <role> [--no-snapshot] [--power-cycle]`: grow a data volume
  to its `size_gb` in `infra.yaml` while it stays attached, then its
  filesystem; `--power-cycle` stops and starts the VM, its services stopped
  cleanly first, when the cloud does not pass the new size to a running VM.
  The storage stack refuses to let Heat grow a volume itself, since Heat
  would detach it from its VM.
- `vm replace <role> [--no-stop] [--no-snapshot]`: replace a broken VM by a
  new one with the same address and data volume (clean stop of its services,
  snapshot, deletion, creation, first-boot checks, then the version it ran
  deployed again); resumes when run again.
- `DEPLOYMENT.md`, a walk-through of a production deployment.

### Changed
- `fink-fat stream` validates its configuration (Kafka consumer properties
  included) before starting, with the same code as `fink-fat config check`.
- The bulk loader (`fink-fat convert --format sql`) and the Postgres sink of
  the stream open their connections through `fink_fat_sql::connect()`.
- The `bad_track_pruning` integration test reports the engine's warnings (a
  failed download of the ephemeris or of the UT1 data) and a summary of the
  run when it fails.

## [1.0.0] - 2026-11-24

Version 1.0 is a complete rewrite of Fink-FAT in Rust. It replaces the Python
package of the 0.x series (last release: v0.17.0); nothing of the former code,
configuration or command-line interface is kept.

### Added

#### Tracking engine (`fink-fat-engine`)
- Multi-hypothesis tracking over banks of topocentric Kalman filters: each
  candidate object is a lineage of competing branches, each branch a Gaussian
  mixture over the unknown distance and radial velocity (ρ, ρ̇), seeded from a
  grid of orbital populations (NEO, main belt, Hildas, Trojans, Centaurs,
  KBOs, …).
- Intra-night seeding by a tracklet linker (time-ordered sweep with an
  incremental linear fit), and a HEALPix space-time index of the alerts.
- Night-after-night association with search regions predicted by the filter
  banks, candidate filters (photometric, cross-track, relative likelihood),
  a log-likelihood-ratio score against the local alert density, a detection
  probability from the limiting magnitude, N-scan pruning and stale-lineage
  purging.
- Two-body heliocentric propagation with light-time correction, JPL
  ephemerides and UT1 data through the `outfit` crate.
- Persistence: a zero-copy `rkyv` snapshot of the live lineages and an
  append-only archive of closed trajectories, so a run resumes where the
  previous one stopped.
- Lineage designations (`FF{YYYY}…`) and per-branch track identifiers that do
  not depend on thread scheduling.
- A validated YAML configuration with physical units (`"5 hours"`,
  `"30 arcmin"`, …), overridable from the environment (`FINK_FAT__` prefix),
  and a reference configuration in `config/engine_config.yaml`.
- Fragment linkage of split arcs (`branching::merge`), available but not yet
  called by the night loop.

#### Command-line interface (`fink-fat`)
- `fink-fat track`: batch tracking of a Parquet alert file, night after night,
  with optional periodic snapshots, structured logs per target and daily log
  rotation.
- `fink-fat stream`: real-time tracking, visit by visit, of Fink's Kafka
  stream of Rubin alerts or of a replayed Parquet dump.
- `fink-fat convert`: export of the tracking state to Parquet files or to
  Postgres.
- `fink-fat submit`: submission of eligible lineages to the Minor Planet
  Center as ADES documents, test endpoint by default, with a dry-run mode and
  a record of every attempt.

#### Real-time pipeline (`fink-fat-stream`)
- Kafka consumer for Fink's livestream (Avro alerts, SASL/SSL), with a
  per-partition watermark that restores arrival order across partitions.
- Visit assembly, a night clock closing nights on the next night's alerts, on
  morning twilight or on the `dayObs` rollover, and deduplication of alerts.
- Crash safety: a journal of the open night and a durable outbox of the rows
  to write, both fsynced before the source is acknowledged; a restart resumes
  the open night.
- Postgres publication without ever blocking tracking: idempotent inserts,
  exponential backoff during outages, and an atomic swap of the trajectory
  tables at each night close.
- Graceful stop on SIGTERM / SIGINT.

#### Database (`fink-fat-sql`)
- Postgres schema for observations, branches, Kalman banks, hypotheses,
  archived trajectories, orbit fits, cross-matches and MPC submissions.
- Versioned migrations with refinery, under an advisory lock.
- Bulk loading with binary `COPY`, and generated schema documentation (tbls).
- SQL linting with SQLFluff and Squawk.

#### ADES and MPC submission (`fink-fat-ades`)
- ADES 2022 document building, local validation of the `submit.xsd`
  constraints, removal of singleton nights.
- Request shaping and response parsing for the MPC submission endpoints, the
  Submission Status API and the WAMO per-observation status API.
- Submission quality tiers deciding which lineages are eligible.

#### Web explorer (`fink-fat-explorer`)
- Dioxus fullstack application on the Postgres database: homepage with
  population plots, a lineage table and a 3D view of the orbits, served from
  an in-memory snapshot rebuilt when the data changes.
- Lineage pages with Kalman metrics, orbit fitting, ADES export.
- Bulk orbit fits and cross-matches against CND and Skybot.
- MPC submission dashboard with live status from the MPC, and a generator for
  the submitter configuration.
- A versioned public API (`/api/v1/...`) to find the lineages of an alert.

#### Evaluation (`fink-fat-eval`)
- Evaluation binaries on labelled data: night-after-night tracking
  (`tracking_analysis`), seeding (`seed_to_bank_analysis`), Kalman bank
  behaviour (`kalman_full_traj_eval`), automatic calibration of the Kalman
  parameters (`kf_calibrate`) and contamination of the search regions
  (`mot_analysis`), with JSON, Parquet and plot outputs.

#### Deployment and tooling
- Docker images of the engine and the explorer, published to GHCR by CI once
  CI is green on `main` or on a release tag.
- `ff-ops` (`deploy/`): a command-line tool managing the production instance
  on OpenStack (Heat stacks for network, storage and machines, cloud-init, SSH
  access through a bastion, volume snapshots, images).
- Rust CI (format, clippy, check, documentation, tests with coverage,
  Postgres and Kafka integration tests), a pre-commit hook running the same
  checks, and rustdoc with KaTeX-rendered equations.
- A README per crate and a project logo.

### Removed
- The Python package `fink_fat/`, its `setup.py` packaging, and the Python
  command-line scripts (`fink_fat`, association, orbit and statistics CLIs).
- The DBSCAN seeding and the OrbFit-based orbit determination, replaced by
  the Kalman filter banks and the `outfit` crate.
- The notebooks, analysis scripts and Python CI of the 0.x series.

[Unreleased]: https://github.com/FusRoman/fink-fat/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/FusRoman/fink-fat/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/FusRoman/fink-fat/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/FusRoman/fink-fat/compare/v0.17.0...v1.0.0
