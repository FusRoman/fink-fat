# fink-fat-eval

Evaluation tools for the Fink-FAT tracking engine. They run the engine
(`fink-fat-engine`) on simulated Rubin alerts whose truth gives the
solar-system object of every detection, and measure where reconstruction
succeeds or fails.

The crate is a library (the shared statistics, reports and plots) plus one
binary per study. It is a development tool: nothing in the production pipeline
depends on it.

## Binaries

| Binary | Purpose | Main outputs |
| --- | --- | --- |
| `tracking_analysis` | Full night-after-night tracking: advances a `BranchCollection` over the run and reports recall, purity, completeness and fragmentation, broken down by population. | `tracking_report.json`, plots (PNG) |
| `mot_analysis` | Contamination study of the predicted search regions: each true trajectory is seeded from the orbit of its first three nights (`fink_fat_engine::tracking::seed::filter_from_first_nights`, as the night loop starts a lineage), then, per visit, how many detections fall inside its lineage filter's region besides the true one, and the NIS calibration of the true detections against χ²(2). | report on stdout |
| `link_prior_calibrate` | Calibration of the intra-night link prior on a simulation (Rubin `DiaSource` alerts and their truth): speed and magnitude-difference densities of true and chance pairs. | the link-prior file read by `seeding.intra_night.prior_file` |

Every binary is selected with `--bin`:

```bash
cargo run --profile evaluation -p fink-fat-eval --bin tracking_analysis -- \
  --stream-config stream.yaml \
  --truth alerts/truth.parquet \
  --output-result eval_out/
```

## Inputs

- **`--stream-config`**: the configuration of `fink-fat stream`, with a
  replay source. It names the alert dump (Rubin `DiaSource` columns), the
  engine configuration (see the [engine README](../fink-fat-engine/README.md))
  and the ingestion settings. The alerts are read and converted exactly as
  the stream does (`fink_fat_stream::source::replay::read_records`, then
  `fink_fat_stream::ingest::convert`, i.e. `photom::io::lsst_alert`: units,
  astrometric floor, TAI → TT, quality cuts, Rubin observer `X05`), then
  grouped by night. Its paths are relative to the working directory.
- **`--truth`**: Parquet with `diaSourceId` and `ObjID`, the simulated object
  of each alert. It is the trajectory id every metric is computed against;
  alerts it does not list (false alerts) belong to no trajectory.
- **`--ground-truth`** (optional): the ground-truth Parquet file of the
  simulated objects. Its `true_a_au` / `true_q_au` columns give the orbital
  population of each trajectory, for the per-population metrics; without
  it every trajectory is of an unknown population.

## Common options

Shared by every binary (`fink_fat_eval::cli::Cli`):

| Option | Meaning |
| --- | --- |
| `-s, --stream-config <STREAM_CONFIG>` | Stream configuration with a replay source (alerts, engine configuration, ingestion). Required. |
| `-t, --truth <TRUTH_FILE>` | Truth of the alerts (`diaSourceId`, `ObjID`). Required. |
| `-o, --output-result <OUTPUT_DIR>` | Directory for reports and plots written to disk. |
| `--ground-truth <GROUND_TRUTH_FILE>` | Ground truth of the simulated objects, for the per-population metrics. |
| `--override-obs-error-arcsec <ARCSEC>` | Replace every observation's `ra_err`/`dec_err` with one value, to sweep astrometric-noise assumptions without regenerating the input. |

### `tracking_analysis`

| Option | Meaning |
| --- | --- |
| `--from-json <JSON_FILE>` | Regenerate the plots from an existing `tracking_report.json`, without running the engine. |
| `--from-snapshot` | Report on the `.rkyv` snapshot written by `fink-fat` under the engine configuration's `storage_path`, instead of simulating the nights. |
| `--list-nights` | Print every night id with its observation count, then exit. |
| `--start-night <N>`, `--end-night <N>`, `--n-nights <N>` | Restrict the run to a range of nights. Tracking always starts from an empty collection at `--start-night`. |
| `--completeness-coverage-threshold <F>` | Fraction of a trajectory a pure branch must cover for the relaxed completeness metric (default `0.8`). |

## Logging

Every binary logs through `tracing`, filtered by the `FINKFAT_LOG`
environment variable (default `warn`):

```bash
FINKFAT_LOG=info cargo run --profile evaluation -p fink-fat-eval --bin mot_analysis -- ...
```

## Library modules

| Module | Content |
| --- | --- |
| `cli` | Shared command-line options and the alert loader (stream configuration + truth). |
| `tracking_report` | Night-after-night tracking statistics and plots. |
| `obs_truth` | Ground-truth `ObsId → TrajId` lookup and seed purity. |
| `charts` | Line-chart and histogram primitives shared by the reports. |
| `snapshot_report` | Statistics and plots of a `BranchCollection` snapshot. |
| `candidate_filters` | Candidate filters evaluated by the contamination study. |
| `geometry_cache` | Observer geometry of a trajectory population, resolved once for every replay. |
| `stats` | Mean / median / min / max of a metric, and its tabular formatting. |
| `population` | Orbital population of a trajectory (main belt, NEO, …), for per-population metrics. |
| `length_bin` | Trajectory-length bins. |

## Build profiles

The workspace `Cargo.toml` defines two profiles for these tools:

| Profile | Settings | Use |
| --- | --- | --- |
| `evaluation` | release optimisations, `lto = false`, `codegen-units = 128`, overflow checks and debug assertions on | investigations: fast incremental rebuilds, numerical bugs (NaN, broken invariants) caught early |
| `evaluation-fast` | release optimisations, thin LTO, `codegen-units = 1`, checks off | full-dataset sweeps once correctness is not in question |

The default debug profile is orders of magnitude slower on real datasets.
