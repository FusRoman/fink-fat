<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/fink-fat-lockup-white.svg">
    <img src="assets/logo/fink-fat-lockup.svg" alt="Fink-FAT — Fink Asteroid Tracker" width="460">
  </picture>
</h1>

<p align="center">
  <b>Finding new Solar System objects in the alert streams of large sky surveys.</b>
</p>

<div align="center">

[![CI](https://github.com/FusRoman/fink-fat/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/FusRoman/fink-fat/actions/workflows/CI.yml) [![codecov](https://codecov.io/gh/FusRoman/fink-fat/branch/main/graph/badge.svg)](https://codecov.io/gh/FusRoman/fink-fat) [![Docs](https://img.shields.io/badge/docs-rustdoc%20%2B%20KaTeX-blue?logo=rust)](#documentation) [![Release](https://img.shields.io/github/v/release/FusRoman/fink-fat?include_prereleases&sort=semver)](https://github.com/FusRoman/fink-fat/releases) [![License: CeCILL-C](https://img.shields.io/badge/license-CeCILL--C-blue)](LICENSE) [![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange?logo=rust)](https://doc.rust-lang.org/edition-guide/rust-2024/)<br>[![Fink](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fastrolabsoftware%2Ffink-badges%2Fmain%2Fendpoints%2Ffink.json)](https://fink-broker.org) [![fink-fat](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fastrolabsoftware%2Ffink-badges%2Fmain%2Fendpoints%2Ffink-fat.json)](https://github.com/FusRoman/fink-fat)

<a href="#quick-start">Quick start</a> · <a href="#how-it-works">How it works</a> · <a href="#documentation">Documentation</a> · <a href="#evaluation">Evaluation</a>

</div>

Fink-FAT finds **new Solar System objects** in the photometric alert streams of
large time-domain surveys (ZTF, Vera C. Rubin / LSST). It links
detections night after night into candidate trajectories, keeps several
association hypotheses alive while the data is ambiguous, and turns the
surviving candidates into orbits and MPC-ready ADES submissions.

The project started as a Python package used inside the
[Fink broker](https://fink-broker.org). Version 1.0 is a full rewrite in
Rust (see [History](#history)).

## How it works

Fink-FAT treats linking as a **tracking problem**, not as a combinatorial
search over all possible combinations of detections:

1. **Intra-night seeding.** Within a night, detections of the same moving
   object are linked into tracklets. A tracklet only constrains the sky
   position and angular rate. Range `ρ` and range-rate `ρ̇` are unknown.
2. **Admissible-region hypotheses.** Each tracklet seeds a *Kalman filter bank*:
   a set of topocentric Kalman filters, one per `(ρ, ρ̇)` node of the
   admissible region. Nodes are weighted by dynamical population priors
   (NEOs, main belt, Hildas, Trojans, Centaurs, Kuiper belt, scattered and
   detached objects).
3. **Night-to-night multi-hypothesis tracking.** Every lineage is propagated to
   each new exposure. Detections inside its predicted search ellipse spawn
   **branches**, which are scored by a log-likelihood ratio against the local
   clutter density, then pruned (top-B / N-scan). Range ambiguity collapses as
   the arc grows.
4. **Discovery and archiving.** Detections that no existing lineage claims seed
   new lineages. Lineages that stop receiving detections are archived, not
   lost: their association history is still a result.
5. **Orbit fitting and submission.** Candidate tracks are fitted (via
   [`outfit`](https://crates.io/crates/outfit)), cross-matched against known
   objects (SkyBoT, CND), ranked by a submission-quality tier and exported as
   ADES XML to the Minor Planet Center.

Steps 1–4 run in the engine. The
[engine README](crates/fink-fat-engine/README.md) describes the algorithms in
detail: state vector, filter equations, scoring, pruning and fragment
merging.

A few principles guide the design:

- **Completeness for unusual objects first.** Fink-FAT aims to find NEOs,
  Centaurs and distant objects, not only main-belt asteroids. Tuning choices
  are judged on metrics split by population, not on aggregate recall alone.
- **Incremental by construction.** Night 0 and night N use the same call
  (`BranchCollection::advance_one_night`). State is a single on-disk snapshot,
  so a nightly cron job and a multi-year replay run the same code.
- **Pure logic, thin I/O.** Algorithms are pure functions over plain data
  types. Postgres, HTTP and filesystem access live at the edges (CLI,
  explorer). For example, `fink-fat-ades` holds no I/O at all, so the CLI and
  the web app always agree on what a valid submission is.
- **Validated, unit-aware configuration.** One YAML file drives the whole
  engine. Unknown keys are rejected. Physical quantities are written with units
  (`"35 arcmin/day"`, `"0.02 au"`). Every validation error is reported at once.

## Workspace layout

| Crate | Path | Role |
| --- | --- | --- |
| `fink-fat` | [`src/`](src/) | Main CLI: `track`, `stream`, `convert`, `submit`. |
| `fink-fat-engine` | [`crates/fink-fat-engine/`](crates/fink-fat-engine/README.md) | Pure core library (no I/O): configuration schema, seeding, space-time bucketing, topocentric Kalman filters, branching / MHT, archive, snapshot encoding. |
| `fink-fat-io` | [`crates/fink-fat-io/`](crates/fink-fat-io/README.md) | I/O of the engine: memory-mapped reads and atomic writes of the snapshot, append-only framed logs with torn-tail repair, archive of closed trajectories, configuration file and environment overrides, JPL ephemeris and UT1 download and cache, log files. |
| `fink-fat-ades` | [`crates/fink-fat-ades/`](crates/fink-fat-ades/README.md) | Pure ADES / MPC logic: document building, local `submit.xsd` validation, submission and status API parsing. |
| `fink-fat-types` | [`crates/fink-fat-types/`](crates/fink-fat-types/README.md) | Domain types shared by several crates and by the explorer's wasm client (no I/O): lineage class, orbit-fit quality tier. |
| `fink-fat-sql` | [`crates/fink-fat-sql/`](crates/fink-fat-sql/README.md) | Postgres sink: table schema (`sql/`), row shapes and `COPY` loaders shared by `convert` and the streaming pipeline, read-side query text shared by `submit` and the explorer. |
| `fink-fat-stream` | [`crates/fink-fat-stream/`](crates/fink-fat-stream/README.md) | Streaming driver library behind `fink-fat stream`: advances the engine visit by visit as Rubin alerts arrive from Fink's Kafka stream or a replayed Parquet dump (visit assembly, night clock, crash-safe night journal, Postgres outbox). |
| `fink-fat-eval` | [`crates/fink-fat-eval/`](crates/fink-fat-eval/README.md) | Evaluation binaries run against labelled datasets (tracking recall/purity, seeding, KF calibration, MOT contamination). |
| `fink-fat-explorer` | [`crates/fink-fat-explorer/`](crates/fink-fat-explorer/README.md) | Dioxus fullstack web app on Postgres: population maps, 3D orbits, lineage pages, orbit fitting, cross-matching, MPC submission dashboard. |

Other notable paths:

| Path | Content |
| --- | --- |
| [`tests/`](tests/) | CLI-level integration tests and small ZTF / LSST night samples. |
| [`config/engine_config.yaml`](config/engine_config.yaml) | Reference engine configuration (the operating point retained by the ground-truth evaluation). |
| [`dockerfile`](dockerfile), [`docker-compose.yml`](docker-compose.yml) | The `engine` and `explorer` images (see [Docker images](#docker-images)); for local work, Postgres, pgAdmin, the explorer (`dev` / `prod` profiles) and a test Kafka broker (`kafka` profile). |
| [`Changelog.md`](Changelog.md) | Release notes. |
| [`deploy/`](deploy/README.md) | `ff-ops`: Python tool that manages the production instance on OpenStack (Heat stacks, VMs, Docker deployments, updates, migrations). |
| [`katex-header.html`](katex-header.html) | KaTeX header so rustdoc renders the maths. |
| [`assets/logo/`](assets/logo/README.md) | Fink-FAT logo: SVG files (light, dark, white) and their design notes. |

## Requirements

- Rust stable (2024 edition).
- A C toolchain, `make` and the OpenSSL headers (`libssl-dev`): librdkafka,
  used by `fink-fat stream`, is compiled from its bundled sources.
- `libfontconfig1-dev` (used by the plotting code in `fink-fat-eval`).
- Network access on first run: the Kalman context downloads the JPL ephemeris
  and UT1 data, and the MPC observatory list. All three are then kept in the
  user's cache directory; the UT1 data is refreshed once a day, and an older
  copy is used while the JPL is unreachable.
- Optional: PostgreSQL (or `docker compose`) for `convert --format sql`,
  `submit` and the explorer.

## Quick start

```bash
cargo build --release
./target/release/fink-fat --help
```

### Track asteroids

```bash
fink-fat track \
  --alerts /path/to/alerts.parquet \
  --config config/engine_config.yaml \
  --progress --logs
```

`--alerts` is a Parquet file holding one night, or several nights with
distinct `night_id`s. Nights are processed in chronological order. The run
loads the `BranchCollection` snapshot from the config's `storage_path` if there
is one, advances it through every night, then writes it back. Closed
trajectories go to an append-only archive log next to the snapshot:

```text
<storage_path>/
├── branch_collection.rkyv          # live lineages (zero-copy rkyv snapshot)
├── archived_trajectories.rkyvlog   # append-only log of closed trajectories
└── fink_fat.<date>.log             # with --logs; rotated daily
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--snapshot-every N` | In batch mode, also checkpoint the snapshot every N nights. |
| `--log-target TARGET=LEVEL` | Per-target log level (repeatable). `--list-log-targets` lists them. |
| `--log-retention-days N` | Override how many daily log files are kept. |

Any configuration key can be overridden from the environment with the
`FINK_FAT__` prefix and `__` as the nesting separator.

### Stream alerts in real time

```bash
fink-fat stream --config stream.yaml --logs
```

`stream` advances the same engine visit by visit as Rubin alerts arrive from
Fink's Kafka livestream (or from a replayed parquet dump), and can feed the
explorer's Postgres database as it goes. The configuration and the crash-safety
guarantees are described in the
[`fink-fat-stream` README](crates/fink-fat-stream/README.md). To run the whole
chain on one machine, see
[Local end-to-end test](#local-end-to-end-test-kafka--postgres--explorer).

### Check a configuration, inspect the database schema

```bash
fink-fat config check --engine config/engine_config.yaml --stream stream.yaml

export FINK_FAT_DATABASE_URL=postgres://finkfat:finkfat@localhost:5432/finkfat_test
fink-fat db status            # applied and pending migrations (--json for scripts); read-only
fink-fat db migrate           # apply the pending ones now
fink-fat db resync            # make the stream's next sync rewrite every trajectory row
fink-fat db adopt-run         # let the stream take the database over from another tracking run
```

`config check` uses the loaders of production and contacts nothing. It also lists
the engine parameters absent from the file, with the default they take (`--json`
for scripts). `db migrate`
is optional: `stream`, `convert --format sql` and `submit` migrate when they start.
`db resync` is a recourse: the stream normally writes only each night's changes
to the trajectory tables, so the rows of the branches it keeps stay as they were
first written. Run it when they must be recomputed (an upgrade that changes how a
column is filled), or when the tables are suspected to diverge from the tracker.
`db adopt-run` is for a tracker whose storage was started again from scratch (or
restored from an older snapshot) over a database it already published to: the
stream refuses to sync such a *tracking run* over the previous one, and logs an
error naming this command. Once run, the stream's next sync resets the engine
tables to its run and unlinks the explorer's history (fits, checks,
submissions) from the previous run's branches.

### Export results

```bash
# Flat Parquet tables
fink-fat convert --config config/engine_config.yaml --format parquet

# Postgres (feeds fink-fat-explorer and `submit`)
fink-fat convert --config config/engine_config.yaml --format sql \
  --database-url postgres://finkfat:finkfat@localhost:5432/finkfat_test \
  --path-observation /path/to/alerts.parquet
```

The Parquet export writes one `<table>.parquet` file per table into
`storage_path`.

### Submit to the Minor Planet Center

```bash
fink-fat submit \
  --csv eligible_lineages.csv \
  --database-url postgres://finkfat:finkfat@localhost:5432/finkfat_test \
  --submitter-config submission.yaml \
  --dry-run
```

`submit` skips lineages that were already submitted, checks that each lineage
is eligible (by quality tier), builds the ADES document and validates it
locally. Then it sends the document and records the outcome in the
`mpc_submissions` table. `--endpoint test` is the default and targets MPC's
test endpoint. Only `--endpoint production` sends a real submission.
`--dry-run` stops before anything leaves the machine. Lineages can also be
given directly (`--lineages FF2026AB1,FF2026AB2` instead of `--csv`, whose
file has a `lineage_designation` column, as downloaded from the explorer's
submission page). `--force` resubmits a lineage that was already sent.

### Explore results in the browser

```bash
docker compose --profile dev up -d            # db + pgAdmin + explorer (hot reload) on :8080
docker compose --profile prod up -d --build   # optimised build on :8081
```

See [`crates/fink-fat-explorer/README.md`](crates/fink-fat-explorer/README.md)
for the build targets, runtime configuration and data loading.

## Docker images

CI publishes two images to GHCR, built from the [`dockerfile`](dockerfile) once
the CI of a push to `main` or of a `vX.Y.Z` tag is green:

| Image | Content |
| --- | --- |
| `ghcr.io/fusroman/fink-fat-engine` | `fink-fat` on `debian:trixie-slim`; runs `fink-fat stream --config /config/stream.yaml --logs` by default. |
| `ghcr.io/fusroman/fink-fat-explorer` | The explorer's `server` binary and its client bundle. |

Tags: `sha-<commit>` for every build, `main` for the latest green `main`,
`vX.Y.Z` for releases. Neither image contains a configuration or a secret:
they are mounted at runtime. Pull requests that change the `dockerfile` build
both images without publishing them. See [`deploy/`](deploy/README.md) for the
production deployment.

## Evaluation

`fink-fat-eval` runs the engine on labelled data (alerts with their
ground-truth object identity) and reports where reconstruction succeeds or
fails. Each tool is a separate binary:

| Binary | Purpose |
| --- | --- |
| `tracking_analysis` | Full night-after-night tracking: recall, purity and fragmentation, broken down by population. |
| `seed_to_bank_analysis` | Intra-night seeding in isolation (every night treated as night 0). |
| `kalman_full_traj_eval` / `kalman_single_traj_eval` | Kalman bank behaviour on ground-truth trajectories (coverage, NEES/RMSE). |
| `kf_calibrate` | Automatic search for search-region / gating / process-noise parameters. |
| `mot_analysis` | Contamination of the predicted search regions by unrelated detections. |

```bash
cargo run --profile evaluation-fast -p fink-fat-eval --bin tracking_analysis -- \
  --alerts /path/to/labelled_alerts.parquet \
  --config config/engine_config.yaml \
  --output-result eval_out/
```

The `evaluation` profile keeps debug assertions and overflow checks to catch
numerical bugs. `evaluation-fast` drops them for full-dataset sweeps.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude fink-fat-explorer --all-targets --all-features -- -D warnings
cargo test --workspace
```

The SQL scripts in `crates/fink-fat-sql/sql/` are linted with
[SQLFluff](https://sqlfluff.com) (style, Postgres dialect) and
[Squawk](https://squawkhq.com) (Postgres DDL safety). Install the pinned
versions once, then run both from the repository root:

```bash
pip install -r crates/fink-fat-sql/sql-lint-requirements.txt
sqlfluff lint crates/fink-fat-sql/sql            # `sqlfluff fix` to reformat
squawk --config crates/fink-fat-sql/.squawk.toml 'crates/fink-fat-sql/sql/**/*.sql'
```

Tests use synthetic or bundled data only. The `sql_convert` integration test
needs a Postgres instance given by `DATABASE_URL`; `docker compose up -d db`
provides one with the same credentials as CI.

A `husky-rs` pre-commit hook runs the SQL linters, Ruff on `deploy/` (needs
`pdm`), fmt, clippy, check and the doc build. CI runs the same jobs, plus the
test suites with coverage (Codecov), the Postgres and Kafka integration tests,
and the `deploy/` tests.

## Local end-to-end test (Kafka → Postgres → explorer)

This section is for developers who want to run the whole real-time chain on
their own machine before deploying it: `fink-fat stream` reads Fink's Kafka
livestream of Rubin alerts, writes to a local Postgres, and the explorer shows
the new data. Every command runs from the repository root.

```text
Fink Kafka ──► fink-fat stream ──► Postgres (docker: db) ──► explorer (docker: app-prod, :8081)
                 │                                             reads the DB; homepage
                 └─ storage_path: snapshot, archive,            refreshed every minute
                    night journal, SQL outbox
```

### Prerequisites

- Docker with the Compose plugin, and the [Requirements](#requirements) above.
  librdkafka is compiled from source: a C toolchain, `make` and `libssl-dev`
  are also needed.
- Fink LSST Kafka access: the bootstrap server, the topic, a consumer
  `group_id` and, if your account has one, a SASL username and password.
  Ask the Fink team for them.
- Memory: the `db` service is tuned for bulk loads (`shared_buffers=8GB` in
  `docker-compose.yml`). On a small machine, lower it locally (for example
  `shared_buffers=1GB`) before starting `db`, and do not commit the change.

### 1. Start from a clean state (optional)

```bash
docker compose down -v        # stops every container; -v also DELETES the database, pgAdmin and cache volumes
rm -rf local_e2e/storage      # the tracker's local state, if a previous test left one
```

Skip `-v` to keep an existing database. A database previously loaded by
`fink-fat convert` works, but its trajectory tables are replaced at the
stream's first night close. Do not run `convert` against the same database
while a stream test is running: `convert` truncates the tables the stream
writes to.

### 2. Start Postgres

```bash
docker compose up -d db
docker compose exec db pg_isready -U finkfat -d finkfat_test   # wait for "accepting connections"
```

There is no migration step to run by hand. `fink-fat stream` applies the
refinery migrations (`crates/fink-fat-sql/sql/migrations/`) and creates the
trajectory tables when it first connects.

### 3. Build `fink-fat`

```bash
cargo build --release -p fink-fat
```

### 4. Write the local configuration

Use a dedicated directory, so the test never touches the reference config or
storage (keep it out of git, for example with
`echo local_e2e/ >> .git/info/exclude`):

```bash
mkdir -p local_e2e
sed 's|^storage_path:.*|storage_path: ./local_e2e/storage|' \
  config/engine_config.yaml > local_e2e/engine_config.yaml

cat > local_e2e/stream.yaml <<'YAML'
engine_config: local_e2e/engine_config.yaml
survey: LSST                      # required; LSST is the only accepted value
ingest:
  error_model: LSST
source:
  kind: kafka
  bootstrap_servers: <host:port given by Fink>
  topics: [<fink topic>]          # e.g. fink_is_solar_system_lsst
  group_id: <your group>_e2e_1    # change the suffix to start over
  # sasl: { username: <user> }    # only if your account has a password
  # Start at the live edge instead of the retained backlog:
  # extra: { auto.offset.reset: latest }
database: {}                      # URL from FINK_FAT_DATABASE_URL
YAML

./target/release/fink-fat config check \
  --engine local_e2e/engine_config.yaml --stream local_e2e/stream.yaml
```

- `survey` has no default: it is written to `observations.survey`, and the
  stream refuses to start without it.
- `config check` validates both files offline (unknown keys, survey, Kafka
  properties) without contacting the broker or the database.
- `database: {}` turns the Postgres sink on. Without a `database:` section,
  the stream runs without a database.
- A new `group_id` starts at the **oldest** retained alert (backlog
  catch-up). This is the fastest way to see the explorer change: the backlog
  holds several nights, and each night closes as soon as an alert of the
  next one arrives.

### 5. Run the stream

```bash
export FINK_FAT_DATABASE_URL=postgres://finkfat:finkfat@localhost:5432/finkfat_test
# export FINK_FAT_KAFKA_PASSWORD=...   # only with `sasl:`

./target/release/fink-fat stream --config local_e2e/stream.yaml \
  --logs --log-target stream=debug
```

The first start downloads the JPL ephemeris, the UT1 data and the MPC
observatory list. With `--logs`, the logs are also written to
`local_e2e/storage/fink_fat_stream.<date>.log`.

### 6. Start the explorer

In a second terminal, with the **same engine config** as the stream:

```bash
ENGINE_CONFIG=./local_e2e/engine_config.yaml docker compose --profile prod up -d --build
docker compose logs -f app-prod     # wait for "homepage snapshot v1 built in X s"
```

Open http://localhost:8081. The first build of the image takes several
minutes. The `dev` profile (http://localhost:8080, hot reload) works too, but
it reads its engine config from `crates/fink-fat-explorer/.env`, and it is
slower: see the [explorer README](crates/fink-fat-explorer/README.md).

### 7. Check each stage

| Stage | Where to look | Expected |
| --- | --- | --- |
| Kafka | stream logs | `caught up with the Kafka stream` once the backlog is consumed |
| Migrations | `SELECT version, name FROM refinery_schema_history;` | `V1 baseline` … `V5 night_tables` |
| Alerts → `observations` | `SELECT count(*) FROM observations;` | grows after every batch |
| Night close → trajectory tables | `SELECT * FROM fink_fat_sync_state;` and `SELECT count(*) FROM branches;` | a new `last_synced_night` and `sync_generation` at every night close |
| Explorer | app-prod logs, homepage | a new `homepage snapshot vN` within a minute of each night close (or **Tools → Refresh**) |

Run the queries with:

```bash
docker compose exec db psql -U finkfat -d finkfat_test -c "SELECT * FROM fink_fat_sync_state;"
```

pgAdmin is also available on http://localhost:5050 (start it with
`docker compose up -d pgadmin`).

**When does the explorer change?** Alerts reach `observations` with every
batch. The trajectory tables, which the explorer's homepage reads, only
change when a night closes. During a backlog catch-up, nights close within
minutes. At the live edge, a night closes at the next morning twilight in
Chile (plus a grace period), or when the first alert of the next night
arrives. Until the first close, the homepage is empty.

### 8. Test the failure cases (optional)

- **Restart**: `Ctrl-C` once stops gracefully. It flushes the SQL outbox and
  keeps the open night in its journal. Run step 5 again: the stream resumes
  at its committed Kafka offsets and replays the journal. A second `Ctrl-C`
  exits at once.
- **Database outage**: `docker compose stop db`, let the stream run (it logs
  the failures and keeps tracking), then `docker compose start db`. The
  outbox (`sql_outbox.v2.rkyvlog`) catches up with a backoff of up to 15 min. A
  missed night sync is caught up at the next close or the next start.

### 9. Stop and clean up

```bash
# Ctrl-C in the stream terminal
docker compose --profile prod down   # add -v to also delete the database
rm -rf local_e2e/storage             # to start the tracker again from scratch
```

Starting the tracker again from scratch while keeping the database is a new
tracking run: its syncs are refused until `fink-fat db adopt-run` (see
[Check a configuration, inspect the database schema](#check-a-configuration-inspect-the-database-schema) above).

Every table is WAL-logged: an unclean shutdown of Postgres loses no committed
sync. If the trajectory tables are ever suspected to diverge from the
tracker's state, `fink-fat db resync` makes the stream rewrite them at its
next night close or start.

### Without Fink access: Kafka integration tests

The `kafka` Compose profile starts a local Redpanda broker. The integration
tests use it to check the Kafka source against a replay (several partitions,
resume at the committed offsets, real Fink alerts) and, with the `db`
service, the whole chain from Kafka to the database. `tests/stream_sql.rs`
checks the Postgres sink and the nightly sync, and `tests/sync_readers.rs`
checks that explorer readers never see a half-applied sync nor block one:

```bash
docker compose up -d db
docker compose --profile kafka up -d kafka
KAFKA_BOOTSTRAP=localhost:19092 cargo test -p fink-fat --test stream_kafka
cargo test -p fink-fat --test stream_sql --test sync_readers
```

`tests/sync_bench.rs` measures the duration and WAL volume of a delta, a
full rewrite and a `convert`, night by night. It is ignored by default, and
replays `tests/data` unless `FINK_FAT_SYNC_BENCH_DATA` names other
observations (a directory of `night_id_<n>.parquet`, or one parquet in the
`track` input format), with `FINK_FAT_SYNC_BENCH_CONFIG` as their engine
configuration and `FINK_FAT_SYNC_BENCH_NIGHTS` as a night limit:

```bash
FINK_FAT_SYNC_BENCH_DATA=/path/to/nights FINK_FAT_SYNC_BENCH_CONFIG=/path/to/config.yaml \
  cargo test --release -p fink-fat --test sync_bench -- --ignored --nocapture
```

## Documentation

For an overview of the algorithms, start with the
[engine README](crates/fink-fat-engine/README.md).

The API reference is generated with rustdoc. Module-level docs explain both
the algorithms and the reasons behind the design choices. KaTeX renders the
equations:

```bash
RUSTDOCFLAGS="--html-in-header $(pwd)/katex-header.html" cargo doc --workspace --no-deps --open
```

Good entry points are `fink_fat_engine::topocentric_kf::kalman_bank` (the
filter bank), `fink_fat_engine::topocentric_kf::branching` (multi-hypothesis
tracking) and `fink_fat_engine::engine_config` (every configuration key and its
units).

## History

[![arXiv: Python version (v0.x)](https://img.shields.io/badge/arXiv-2305.01123%20%C2%B7%20Python%20v0.x-b31b1b?logo=arxiv)](https://arxiv.org/abs/2305.01123)

The first Fink-FAT was a Python package that ran inside the
[Fink broker](https://fink-broker.org). It is described in
[arXiv:2305.01123](https://arxiv.org/abs/2305.01123); its last release is
[v0.17.0](https://github.com/FusRoman/fink-fat/releases).

> [!NOTE]
> The paper describes that Python version, not this one. Version 1.0 is a
> complete rewrite in Rust, with a different architecture and association
> method (multi-hypothesis tracking over banks of topocentric Kalman filters,
> see [How it works](#how-it-works)). Use the paper for the history of the
> project, not as a description of the current code.

## License

Fink-FAT is distributed under the
[CeCILL-C](https://cecill.info/licences/Licence_CeCILL-C_V1-en.html) free
software license, a French LGPL-style license compatible with EU law. See
[LICENSE](LICENSE).

## AI Disclosure

D3 — [daliascale.org](https://daliascale.org)

D3: Human and AI act as creative partners. AI shapes ideas or output in meaningful ways, but humans retain authorial control.