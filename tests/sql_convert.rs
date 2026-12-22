//! Black-box integration test for `fink-fat convert --format sql`.
//!
//! Same pattern as `tests/reconstruction.rs`: `fink-fat` is a binary-only
//! crate (no `src/lib.rs`), so a test in `tests/` cannot call
//! the conversion directly — it invokes the compiled
//! binary via [`assert_cmd`] instead, then inspects the result with its own,
//! independent Postgres connection.
//!
//! **Requires a running Postgres** and **destroys the contents of its 8
//! bulk-loaded tables** (`fink_fat_sql::write_bulk_tables` always
//! `TRUNCATE`s them). CI
//! provides a throwaway instance for this (see the `sql-integration-test`
//! job in `.github/workflows/CI.yml`); locally, use the repo's
//! `docker-compose.yml`:
//!
//! ```text
//! docker compose up -d db
//! cargo test --test sql_convert
//! ```
//!
//! Override `DATABASE_URL` in the environment to point at a different
//! instance; defaults to the `docker-compose.yml` `db` service reached from
//! the host.

mod common;

use common::{FIRST_NIGHT, N_NIGHTS, database_url, sorted_night_paths, write_combined_parquet};
use fink_fat_sql::Survey;

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use postgres::{Client, NoTls};
use tempfile::TempDir;

const CONFIG_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/config.yaml");
/// One ZTF fixture reshaped as an LSST one: `mpc_code_obs = "X05"` and
/// `objectId` synthesized from `id`, as for the batch LSST datasets (LSST has
/// no per-object field to draw from upstream). Kept in a separate directory from
/// `tests/data` so `tests/reconstruction.rs`'s `list_nights_sorted` (which
/// globs every `night_id_<N>.parquet` under `tests/data` for its full
/// 177-night non-regression run) never picks it up.
const LSST_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data_lsst/night_id_2937.parquet"
);

/// Writes the ZTF nights this test tracks and then converts — the shared
/// window of [`N_NIGHTS`] fixture nights from [`FIRST_NIGHT`] — as one
/// parquet at `out_path`, and returns it. A lineage starts only from a chain
/// of three nights with tracklets, so a single night would leave every
/// trajectory table empty. The combined file is both the `track` input (one
/// batch run, advanced night by night) and the `convert --path-observation`
/// input: the `tests/data` fixtures are already shaped like the candid-keyed
/// alert parquet `read_observation_rows` expects (see
/// `src/converter/observations.rs`), `objectId` column included.
fn write_ztf_nights(out_path: &Path) -> PathBuf {
    let paths: Vec<PathBuf> = sorted_night_paths()
        .into_iter()
        .skip(FIRST_NIGHT)
        .take(N_NIGHTS)
        .collect();
    assert!(
        !paths.is_empty(),
        "tests/data should contain night fixtures"
    );
    write_combined_parquet(&paths, out_path);
    out_path.to_path_buf()
}

/// Runs `fink-fat track --alerts <alerts_path> --config tests/config.yaml`,
/// asserting success — produces the snapshot + archive log `convert` reads.
fn run_track(alerts_path: &str) {
    Command::cargo_bin(assert_cmd::pkg_name!())
        .expect("binary should build")
        .args(["track", "--alerts", alerts_path, "--config", CONFIG_PATH])
        .assert()
        .success();
}

/// Runs `fink-fat convert --format sql ...` against `database_url`, loading
/// `observations_path` into the `observations` table, asserting success.
fn run_convert_sql(observations_path: &str, database_url: &str) {
    Command::cargo_bin(assert_cmd::pkg_name!())
        .expect("binary should build")
        .args([
            "convert",
            "--config",
            CONFIG_PATH,
            "--format",
            "sql",
            "--database-url",
            database_url,
            "--path-observation",
            observations_path,
        ])
        .assert()
        .success();
}

/// One table's row count and whether it is WAL-logged.
struct TableStatus {
    row_count: i64,
    is_logged: bool,
}

fn table_status(client: &mut Client, table: &str) -> TableStatus {
    let row_count: i64 = client
        .query_one(&format!("SELECT count(*) FROM {table}"), &[])
        .unwrap_or_else(|e| panic!("count rows in {table}: {e}"))
        .get(0);
    // `relpersistence`: 'u' = unlogged, 'p' = permanent (logged), 't' = temp.
    let relpersistence: i8 = client
        .query_one(
            "SELECT relpersistence FROM pg_class WHERE relname = $1",
            &[&table],
        )
        .unwrap_or_else(|e| panic!("look up pg_class for {table}: {e}"))
        .get(0);
    TableStatus {
        row_count,
        is_logged: relpersistence as u8 as char == 'p',
    }
}

fn constraint_exists(client: &mut Client, conname: &str) -> bool {
    let count: i64 = client
        .query_one(
            "SELECT count(*) FROM pg_constraint WHERE conname = $1",
            &[&conname],
        )
        .expect("query pg_constraint")
        .get(0);
    count > 0
}

/// Runs `track` then `convert --format sql` against `night_str`, then checks
/// every table/constraint invariant `convert` is supposed to leave behind.
/// Shared by both survey cases below — see
/// [`convert_sql_loads_logged_tables_with_constraints_restored`].
///
/// `expect_trajectories`: whether the input is long enough to start
/// lineages, so that every trajectory table must hold rows; otherwise only
/// `observations` must, the others only have to exist.
fn assert_conversion_succeeded(
    night_str: &str,
    database_url: &str,
    survey: Survey,
    expect_trajectories: bool,
) {
    run_track(night_str);
    run_convert_sql(night_str, database_url);

    let mut client = Client::connect(database_url, NoTls).unwrap_or_else(|e| {
        panic!("connect to {database_url}: {e} (is `docker compose up -d db` running?)")
    });

    for table in [
        "observations",
        "branches",
        "kf_bank",
        "branch_observations",
        "hypotheses",
        "kf_state",
        "archived_trajectories",
    ] {
        let status = table_status(&mut client, table);
        // `archived_trajectories` only gains rows once a lineage goes
        // `max_lineage_lifetime_nights` (10, see tests/config.yaml) nights
        // without a real update and gets purged as stale (see
        // `crate::topocentric_kf::branching::pruning::purge_stale_lineages`)
        // — not guaranteed within the nights this test tracks, so it's
        // exempted from the "at least one row" check and only has to exist.
        let must_hold_rows =
            table == "observations" || (expect_trajectories && table != "archived_trajectories");
        if must_hold_rows {
            assert!(
                status.row_count > 0,
                "{table} should hold at least one row after converting the night fixtures"
            );
        }
        // Every table is WAL-logged: the streaming pipeline updates them in
        // place night after night (see migrations/V3__incremental_sync.sql,
        // which creates the trajectory tables LOGGED).
        assert!(
            status.is_logged,
            "{table}: unexpected persistence after `convert` (see crates/fink-fat-sql/src/schema.rs)"
        );
    }

    // Rebuilt by `bulk_load/restore_trajectory_constraints.sql` after the COPYs — see
    // `crates/fink-fat-sql/src/schema.rs`.
    for conname in [
        "kf_bank_branch_id_fkey",
        "branch_observations_branch_id_fkey",
        "branch_observations_obs_id_fkey",
        "hypotheses_branch_id_fkey",
        "kf_state_hypothesis_id_fkey",
    ] {
        assert!(
            constraint_exists(&mut client, conname),
            "{conname} should exist after `convert` finishes"
        );
    }

    // `branch_observations`'s primary key (`branch_id, position`) is never
    // dropped during the bulk load (see `schema::drop_trajectory_constraints`),
    // so it should already have rejected any duplicate had one been written;
    // this just double-checks the invariant end to end.
    let (n_rows, n_distinct): (i64, i64) = {
        let row = client
            .query_one(
                "SELECT count(*), count(DISTINCT (branch_id, position)) FROM branch_observations",
                &[],
            )
            .expect("query branch_observations");
        (row.get(0), row.get(1))
    };
    assert_eq!(
        n_rows, n_distinct,
        "branch_observations should have no duplicate (branch_id, position) pairs"
    );

    // Every row's survey comes from its `mpc_code_obs`, and `object_id` is the
    // parquet's `objectId` column, never rewritten from `id`.
    let surveys: Vec<(String, String)> = client
        .query(
            "SELECT DISTINCT survey, mpc_code_obs FROM observations",
            &[],
        )
        .expect("query surveys")
        .iter()
        .map(|row| (row.get(0), row.get(1)))
        .collect();
    assert_eq!(
        surveys,
        vec![(survey.as_str().to_string(), survey.mpc_code().to_string())]
    );
    let (n_observations, n_object_is_source): (i64, i64) = {
        let row = client
            .query_one(
                "SELECT count(*), count(*) FILTER (WHERE object_id = id::text) FROM observations",
                &[],
            )
            .expect("query object ids");
        (row.get(0), row.get(1))
    };
    let expected_object_is_source = match survey {
        // ZTF fixtures carry their own `objectId`, distinct from `candid`.
        Survey::Ztf => 0,
        // The LSST fixture synthesizes `objectId` from `id`.
        Survey::Lsst => n_observations,
    };
    assert_eq!(n_object_is_source, expected_object_is_source);
}

/// Covers both surveys `read_observation_rows` has to parse — ZTF
/// (`tests/data`, `mpc_code_obs = "I41"`) and LSST (`tests/data_lsst`,
/// `mpc_code_obs = "X05"`) — sequentially, in a single `#[test]`.
///
/// The ZTF case tracks enough nights to start lineages and checks every
/// trajectory table. The LSST case is one night, too short to start a
/// lineage (three nights of tracklets are needed): it checks the survey
/// parsing of `observations`, which is all that depends on the survey; its
/// trajectory tables only have to exist. (The LSST fixture is a ZTF night
/// relabelled `X05`: its positions were simulated from Palomar, so tracking
/// several such nights from Rubin's site would not be a meaningful test.)
///
/// Deliberately *not* two separate `#[test]` functions: both cases set the
/// process-global `FINK_FAT__STORAGE_PATH` env var and `convert` always
/// `TRUNCATE`s the same shared Postgres tables (see the module doc), so two
/// tests in this binary running concurrently (`cargo test`'s default) would
/// race each other. Running both cases inside one test keeps the existing
/// "this test is the only one in this binary" safety invariant true instead
/// of silently invalidating it by adding a sibling `#[test]`.
#[test]
fn convert_sql_loads_logged_tables_with_constraints_restored() {
    let fixture_dir = TempDir::new().expect("create fixture tempdir");
    let ztf_nights = write_ztf_nights(&fixture_dir.path().join("ztf_nights.parquet"));
    let database_url = database_url();

    for (night_str, survey, expect_trajectories) in [
        (
            ztf_nights.to_str().expect("utf8 fixture path"),
            Survey::Ztf,
            true,
        ),
        (LSST_FIXTURE, Survey::Lsst, false),
    ] {
        let storage_dir = TempDir::new().expect("create storage tempdir");
        // SAFETY: this test is the only one in this binary and does not run
        // concurrently with other tests mutating this env var — see this
        // function's doc comment for why both survey cases stay inside it
        // rather than becoming separate `#[test]`s.
        unsafe {
            std::env::set_var("FINK_FAT__STORAGE_PATH", storage_dir.path());
        }

        assert_conversion_succeeded(night_str, &database_url, survey, expect_trajectories);
    }
}
