//! Black-box, non-regression integration test: run the real `fink-fat`
//! binary over the full 177-night `tests/data/` fixture (20 known synthetic
//! asteroids tagged via `traj_id`), alternating single-night and
//! batch-night CLI invocations against the same on-disk snapshot, then
//! grade the resulting `BranchCollection` against ground truth.
//!
//! There is no ground-truth orbital-elements file for this fixture (only
//! the `traj_id` observation labeling), so orbit checks are limited to
//! physical plausibility (bound, finite Keplerian elements) rather than
//! comparison to a known truth.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use assert_cmd::Command;
use fink_fat_engine::tracking::{ArchivedTrajectory, Branch};
use fink_fat_eval::{cli::load_data, obs_truth::ObsTrajLookup};
use fink_fat_io::snapshot;
use outfit::OrbitalElements;
use photom::TrajId;
use photom::observation_dataset::{ObsDataset, ObsId};
use polars::prelude::*;
use tempfile::TempDir;

const CONFIG_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/config.yaml");
const DATA_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

/// A source parquet file for one night, plus its parsed `night_id`.
struct NightFile {
    night_id: u32,
    path: PathBuf,
}

/// List every `tests/data/night_id_<N>.parquet` file, sorted by `night_id`.
fn list_nights_sorted() -> Vec<NightFile> {
    let mut nights: Vec<NightFile> = std::fs::read_dir(DATA_DIR)
        .expect("read tests/data dir")
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("parquet") {
                return None;
            }
            let stem = path.file_stem()?.to_str()?.to_string();
            let night_id: u32 = stem.strip_prefix("night_id_")?.parse().ok()?;
            Some(NightFile { night_id, path })
        })
        .collect();
    nights.sort_by_key(|n| n.night_id);
    nights
}

/// Concatenate the given per-night parquet files into a single parquet file
/// at `out_path` (used for batch-mode invocations and for loading combined
/// ground truth).
fn write_combined_parquet(files: &[PathBuf], out_path: &Path) {
    let lfs: Vec<LazyFrame> = files
        .iter()
        .map(|p| {
            LazyFrame::scan_parquet(p.to_str().expect("utf8 path").into(), Default::default())
                .expect("scan_parquet")
        })
        .collect();
    let mut df = concat(&lfs, UnionArgs::default())
        .expect("concat lazy frames")
        .collect()
        .expect("collect combined dataframe");
    let file = File::create(out_path).expect("create combined parquet file");
    ParquetWriter::new(file)
        .finish(&mut df)
        .expect("write combined parquet");
}

/// Run one `fink-fat` invocation against `alerts_path`, asserting success.
/// Inherits `FINK_FAT__STORAGE_PATH` from the test process's own
/// environment (set once at the top of the test).
fn run_fink_fat(alerts_path: &str) {
    Command::cargo_bin(assert_cmd::pkg_name!())
        .expect("binary should build")
        .args(["track", "--alerts", alerts_path, "--config", CONFIG_PATH])
        .assert()
        .success();
}

/// `ObsId -> night_id` of every observation in the parquet file at `path`
/// (its `id` and `night_id` columns).
fn night_of_obs(path: &Path) -> HashMap<ObsId, u32> {
    let df = LazyFrame::scan_parquet(path.to_str().expect("utf8 path").into(), Default::default())
        .expect("scan_parquet")
        .select([col("id"), col("night_id")])
        .collect()
        .expect("collect id/night_id columns");
    let ids = df.column("id").expect("id column");
    let nights = df.column("night_id").expect("night_id column");
    ids.u64()
        .expect("id is UInt64")
        .into_no_null_iter()
        .zip(
            nights
                .u32()
                .expect("night_id is UInt32")
                .into_no_null_iter(),
        )
        .collect()
}

/// Every ground-truth trajectory's observation ids.
fn trajectory_obs_ids(obs_dataset: &ObsDataset) -> HashMap<TrajId, Vec<ObsId>> {
    let mut by_traj: HashMap<TrajId, Vec<ObsId>> = HashMap::new();
    for (traj, obs) in obs_dataset.iter_full_trajectory().into_iter().flatten() {
        by_traj.entry(traj).or_default().push(*obs.id());
    }
    by_traj
}

/// Where an observation missing from its trajectory's best branch went,
/// relative to that best branch's lineage. Variants are ordered by
/// precedence: an observation held by several owners is counted under the
/// first matching one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MissingFate {
    /// In another live branch of the best branch's own lineage.
    SiblingBranch,
    /// In a live branch of a different lineage (the object was split
    /// across lineages, e.g. re-seeded after a lineage died).
    OtherLiveLineage,
    /// Only in a lineage archived during the run.
    Archived,
    /// In no live or archived branch.
    Unclaimed,
}

impl MissingFate {
    /// Short column label.
    fn label(self) -> &'static str {
        match self {
            MissingFate::SiblingBranch => "sibling",
            MissingFate::OtherLiveLineage => "other_lineage",
            MissingFate::Archived => "archived",
            MissingFate::Unclaimed => "unclaimed",
        }
    }
}

/// Classify one missing observation from the lineages that hold it.
///
/// # Arguments
/// * `live_lineages` – Lineage ids of the live branches holding it.
/// * `in_archive` – Whether an archived trajectory holds it.
/// * `best_lineage` – Lineage id of the trajectory's best branch.
fn classify_missing(live_lineages: &[u64], in_archive: bool, best_lineage: u64) -> MissingFate {
    if live_lineages.contains(&best_lineage) {
        MissingFate::SiblingBranch
    } else if !live_lineages.is_empty() {
        MissingFate::OtherLiveLineage
    } else if in_archive {
        MissingFate::Archived
    } else {
        MissingFate::Unclaimed
    }
}

/// Print, for every trajectory its best branch does not fully cover, the
/// observations it misses, night by night, and where each went (see
/// [`MissingFate`]). Diagnostic only: never fails the test. Tells a lineage
/// that starts late (missing nights at the start of the arc, `unclaimed`)
/// from one cut in two (`other_lineage` / `archived` after the best
/// branch's arc).
///
/// # Arguments
/// * `traj_ids` – Trajectories in print order.
/// * `best_overlap` – `traj_id -> (overlap, branch index)`.
/// * `branches` – The final live branches.
/// * `archived` – Every trajectory archived during the run.
/// * `traj_obs` – Every trajectory's observation ids.
/// * `night_of` – Every observation's `night_id`.
fn print_missing_obs_diagnostic(
    traj_ids: &[TrajId],
    best_overlap: &HashMap<TrajId, (usize, usize)>,
    branches: &[Branch],
    archived: &[ArchivedTrajectory],
    traj_obs: &HashMap<TrajId, Vec<ObsId>>,
    night_of: &HashMap<ObsId, u32>,
) {
    let mut live_owners: HashMap<ObsId, Vec<u64>> = HashMap::new();
    for branch in branches {
        for &obs_id in branch.track_ids() {
            live_owners
                .entry(obs_id)
                .or_default()
                .push(branch.lineage_id);
        }
    }
    let archived_obs: HashSet<ObsId> = archived
        .iter()
        .flat_map(|traj| traj.track_ids.iter().copied())
        .collect();
    let night_span = |ids: &mut dyn Iterator<Item = ObsId>| {
        let nights: Vec<u32> = ids.filter_map(|id| night_of.get(&id).copied()).collect();
        (
            nights.iter().min().copied().unwrap_or_default(),
            nights.iter().max().copied().unwrap_or_default(),
        )
    };

    println!("Missing-observation diagnostic (observations absent from each best branch):");
    for traj in traj_ids {
        let Some(&(overlap, branch_idx)) = best_overlap.get(traj) else {
            continue;
        };
        let obs_ids = &traj_obs[traj];
        if overlap == obs_ids.len() {
            continue;
        }
        let best = &branches[branch_idx];
        let best_ids: HashSet<ObsId> = best.track_ids().iter().copied().collect();

        // The trajectory's nights, in order, to place each gap in its arc.
        let mut traj_nights: Vec<u32> = obs_ids
            .iter()
            .filter_map(|id| night_of.get(id).copied())
            .collect();
        traj_nights.sort_unstable();
        traj_nights.dedup();

        // night_id -> (observations of the trajectory that night, fate counts)
        let mut per_night: BTreeMap<u32, (usize, BTreeMap<MissingFate, usize>)> = BTreeMap::new();
        for &obs_id in obs_ids {
            let night = night_of.get(&obs_id).copied().unwrap_or_default();
            let entry = per_night.entry(night).or_default();
            entry.0 += 1;
            if !best_ids.contains(&obs_id) {
                let owners = live_owners.get(&obs_id).map(Vec::as_slice).unwrap_or(&[]);
                let fate =
                    classify_missing(owners, archived_obs.contains(&obs_id), best.lineage_id);
                *entry.1.entry(fate).or_insert(0) += 1;
            }
        }

        let (truth_first, truth_last) = night_span(&mut obs_ids.iter().copied());
        let (best_first, best_last) = night_span(&mut best.track_ids().iter().copied());
        println!(
            "traj {traj}: {} missing / {} — best branch lineage {} spans nights {best_first}..{best_last} \
             (truth {truth_first}..{truth_last}, {} nights)",
            obs_ids.len() - overlap,
            obs_ids.len(),
            best.lineage_id,
            traj_nights.len(),
        );
        for (night, (n_obs_night, fates)) in &per_night {
            if fates.is_empty() {
                continue;
            }
            let rank = traj_nights.binary_search(night).map_or(0, |k| k + 1);
            let n_missing: usize = fates.values().sum();
            let fates_str: Vec<String> = fates
                .iter()
                .map(|(fate, n)| format!("{}={n}", fate.label()))
                .collect();
            println!(
                "    night {night} [{rank:>3}/{}]: {n_missing}/{n_obs_night} missing  {}",
                traj_nights.len(),
                fates_str.join(" ")
            );
        }
    }
    println!();
}

#[test]
fn alternating_single_and_batch_modes_reconstruct_known_trajectories() {
    let nights = list_nights_sorted();
    assert!(
        !nights.is_empty(),
        "tests/data should contain per-night parquet fixtures"
    );

    let storage_dir = TempDir::new().expect("create storage tempdir");
    // SAFETY: this test is the only one in this binary and does not run
    // concurrently with other tests mutating this env var.
    unsafe {
        std::env::set_var("FINK_FAT__STORAGE_PATH", storage_dir.path());
    }

    let batch_dir = TempDir::new().expect("create batch-fixture tempdir");

    // Alternating chunks: [single][batch][single][batch][single][batch],
    // resuming from the same on-disk snapshot throughout.
    let n = nights.len();
    let boundaries: Vec<usize> = [3usize, 40, 45, 150, 160, n]
        .into_iter()
        .map(|b| b.min(n))
        .collect();

    let mut start = 0;
    for (chunk_idx, &end) in boundaries.iter().enumerate() {
        if end <= start {
            continue;
        }
        let chunk = &nights[start..end];
        let is_batch = chunk_idx % 2 == 1;
        if is_batch {
            let combined_path = batch_dir.path().join(format!("batch_{chunk_idx}.parquet"));
            let paths: Vec<PathBuf> = chunk.iter().map(|nf| nf.path.clone()).collect();
            write_combined_parquet(&paths, &combined_path);
            run_fink_fat(combined_path.to_str().expect("utf8 path"));
        } else {
            for night in chunk {
                run_fink_fat(night.path.to_str().expect("utf8 path"));
            }
        }
        start = end;
    }

    // ---- Reload final state ----
    let engine_config = fink_fat_io::config::load_engine_config(camino::Utf8Path::new(CONFIG_PATH))
        .expect("reload engine config");
    assert_eq!(
        engine_config.storage_path().as_str(),
        storage_dir.path().to_str().expect("utf8 tempdir path"),
        "FINK_FAT__STORAGE_PATH override should have taken effect"
    );
    let snapshot_path = engine_config.snapshot_path();
    let collection = snapshot::load(&snapshot_path).expect("load final snapshot");

    assert_eq!(
        collection.current_step,
        nights.len(),
        "every night should be counted exactly once regardless of single/batch mode"
    );

    // ---- Ground truth ----
    let all_files: Vec<PathBuf> = nights.iter().map(|nf| nf.path.clone()).collect();
    let combined_gt_path = batch_dir.path().join("combined_ground_truth.parquet");
    write_combined_parquet(&all_files, &combined_gt_path);
    let obs_dataset = load_data(combined_gt_path.to_str().expect("utf8 path"), None);
    let ground_truth = ObsTrajLookup::build(&obs_dataset);
    assert!(
        ground_truth.has_ground_truth(),
        "test fixtures must carry traj_id ground truth"
    );
    let obs_counts = ground_truth.obs_counts_by_traj();

    // ---- Best-overlapping branch per ground-truth trajectory ----
    // traj_id -> (overlap_count, branch_index)
    let mut best_overlap: HashMap<TrajId, (usize, usize)> = HashMap::new();
    for (branch_idx, branch) in collection.branches.iter().enumerate() {
        let mut counts: HashMap<TrajId, usize> = HashMap::new();
        for &obs_id in branch.track_ids() {
            if let Some(traj) = ground_truth.traj_of(obs_id) {
                *counts.entry(traj.clone()).or_insert(0) += 1;
            }
        }
        for (traj, count) in counts {
            let entry = best_overlap.entry(traj).or_insert((0, branch_idx));
            if count > entry.0 {
                *entry = (count, branch_idx);
            }
        }
    }

    let mut traj_ids: Vec<TrajId> = obs_counts.keys().cloned().collect();
    traj_ids.sort_by_key(|t| match t {
        TrajId::Int(n) => *n,
        TrajId::Str(_) => u32::MAX,
    });

    // Non-regression baseline: (traj_id, n_obs, best_overlap) as observed on
    // this fixture with the three-night seeding (tracklets → links → chains
    // → Gauss orbit). Every best-matching branch is 100% pure (no
    // cross-object contamination) — recall is the only axis that varies.
    //
    // The missing observations are all seeding latency, never a lineage
    // split nor an extension miss (the missing-observation diagnostic shows
    // them `unclaimed`, at the start of the arcs or on single-detection
    // nights inside them):
    // - a lineage starts only from a chain of three nights with tracklets
    //   linked within the inter-night `max_delay` (15 nights), so the nights
    //   before the chain's first one are lost;
    // - a night's detections spanning less than the intra-night `min_span`
    //   (10 min), single detections included, form no tracklet and never
    //   reach the seeding's window, so no chain can take them.
    //   Most of the arcs' early nights in this fixture are such nights.
    // The previous admissible-region grid seeding started from pairs without
    // a span constraint and covered 4377/4414 observations; this seeding
    // covers 4327/4414.
    //
    // One exception to the seeding latency: traj 8 loses four single
    // detections early in its arc (lineage nights 3–8) to the gate. Since
    // the gate is a χ²(2) quantile on a consistent innovation covariance
    // (`q0 = 1e-13`, no model noise, `gate_chi2 = 23.03`), a young lineage's
    // heavier NIS tail can reject a true detection; it was 222/223 under the
    // previous, wider gate (`gate_chi2 = 100` on an inflated covariance).
    let baseline: HashMap<u32, (usize, usize)> = HashMap::from([
        (1, (247, 233)),
        (2, (237, 223)),
        (3, (236, 231)),
        (4, (233, 228)),
        (5, (232, 231)),
        (6, (227, 227)),
        (7, (225, 223)),
        (8, (223, 219)),
        (9, (218, 216)),
        (10, (217, 206)),
        (11, (215, 215)),
        (12, (215, 215)),
        (13, (214, 207)),
        (14, (212, 211)),
        (15, (212, 210)),
        (16, (211, 211)),
        (17, (210, 203)),
        (19, (210, 210)),
        (20, (210, 204)),
        (21, (210, 204)),
    ]);

    // Collected rather than asserted inline, so the full table always prints
    // before the test fails on any regression — panicking mid-loop (the
    // previous behavior) hid every trajectory after the first mismatch,
    // which is exactly the information needed to judge whether a change
    // helped, hurt, or was neutral across the whole fixture.
    let mut failures: Vec<String> = Vec::new();

    println!(
        "\n{:<10} {:>8} {:>10} {:>10}  orbit (a [AU], e, i [deg])",
        "traj_id", "n_obs", "recall", "precision"
    );
    for traj in &traj_ids {
        let n_obs = obs_counts[traj];
        let TrajId::Int(traj_num) = traj else {
            panic!("test fixtures use UInt32 traj_id columns, got {traj:?}");
        };
        let &(expected_n_obs, expected_overlap) = baseline
            .get(traj_num)
            .unwrap_or_else(|| panic!("no non-regression baseline recorded for traj {traj}"));
        if n_obs != expected_n_obs {
            failures.push(format!(
                "traj {traj}: fixture observation count changed (was {expected_n_obs}, now {n_obs}) \
                 — update the baseline if tests/data was intentionally regenerated"
            ));
        }

        match best_overlap.get(traj) {
            Some(&(overlap, branch_idx)) => {
                if overlap != expected_overlap {
                    failures.push(format!(
                        "traj {traj}: reconstruction regressed — best-branch overlap was \
                         {expected_overlap}/{n_obs}, now {overlap}/{n_obs}"
                    ));
                }

                let branch = &collection.branches[branch_idx];
                let recall = overlap as f64 / n_obs as f64;
                let precision = overlap as f64 / branch.track_ids().len() as f64;
                if precision != 1.0 {
                    failures.push(format!(
                        "traj {traj}: best-matching branch is no longer pure ({:.1}% precision) \
                         — a cross-object contamination regression",
                        precision * 100.0
                    ));
                }

                let orbit_str = if recall >= 0.8 {
                    match branch.filter.kf().to_orbit() {
                        OrbitalElements::Keplerian { elements, .. } => {
                            if !(0.0..1.0).contains(&elements.eccentricity) {
                                failures.push(format!(
                                    "traj {traj}: eccentricity {} is not a bound orbit",
                                    elements.eccentricity
                                ));
                            }
                            if !(elements.semi_major_axis.is_finite()
                                && elements.semi_major_axis > 0.0)
                            {
                                failures.push(format!(
                                    "traj {traj}: implausible semi-major axis {}",
                                    elements.semi_major_axis
                                ));
                            }
                            if !elements.inclination.is_finite() {
                                failures.push(format!("traj {traj}: non-finite inclination"));
                            }
                            format!(
                                "a={:.3} e={:.3} i={:.2}",
                                elements.semi_major_axis,
                                elements.eccentricity,
                                elements.inclination.to_degrees()
                            )
                        }
                        _ => "non-Keplerian orbit".to_string(),
                    }
                } else {
                    "-".to_string()
                };

                println!(
                    "{:<10} {:>8} overlap={:<6} {:>9.1}% {:>9.1}%  {}",
                    traj.to_string(),
                    n_obs,
                    overlap,
                    recall * 100.0,
                    precision * 100.0,
                    orbit_str
                );
            }
            None => {
                if expected_overlap != 0 {
                    failures.push(format!(
                        "traj {traj}: reconstruction regressed — completely missed \
                         (baseline expected overlap {expected_overlap}/{n_obs})"
                    ));
                }
                println!(
                    "{:<10} {:>8} {:>10} {:>10}  -",
                    traj.to_string(),
                    n_obs,
                    "MISSED",
                    "-"
                );
            }
        }
    }
    println!();

    let archived = fink_fat_io::archive::read_log(&engine_config.archive_log_path())
        .expect("read the archived-trajectory log");
    print_missing_obs_diagnostic(
        &traj_ids,
        &best_overlap,
        &collection.branches,
        &archived,
        &trajectory_obs_ids(&obs_dataset),
        &night_of_obs(&combined_gt_path),
    );

    assert!(
        failures.is_empty(),
        "{} non-regression check(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
