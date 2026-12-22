use std::fs::File;

use fink_fat_engine::topocentric_kf::{
    branching::BranchCollection, single_kalman::KFStateSnapshot,
};
use polars::prelude::*;

/// Convert one fixed-size (or ragged) value per row into a Polars `List`
/// column: [`Column::new`] only accepts a flat `Vec<T>` directly, so a
/// `Vec<Vec<T>>` needs each row wrapped in its own unnamed [`Series`] first.
fn to_list_series<T>(rows: Vec<Vec<T>>) -> Vec<Series>
where
    Series: NamedFrom<Vec<T>, [T]>,
{
    rows.into_iter()
        .map(|row| Series::new(PlSmallStr::EMPTY, row))
        .collect()
}

/// The four tables a [`BranchCollection`] is translated into: `branches`,
/// `branch_observations` and `kf_state` (each branch's Kalman filter), joined
/// by `branch_id`. `archived_trajectories` stands alone (no live filter to
/// join against), keyed by its own `designation`.
pub struct BranchCollectionDataFrames {
    pub branches: DataFrame,
    pub branch_observations: DataFrame,
    pub kf_state: DataFrame,
    pub archived_trajectories: DataFrame,
}

/// Columns shared by the `kf_state` and `archived_trajectories` tables,
/// built from a single [`KFStateSnapshot`] — used both for a live
/// branch filter's `kf().to_snapshot()` and an archived trajectory's already-
/// snapshotted `map_state`, so the two tables encode a `KFState` identically.
#[derive(Default)]
pub(crate) struct KfStateColumns {
    ra: Vec<f64>,
    dec: Vec<f64>,
    ra_dot: Vec<f64>,
    dec_dot: Vec<f64>,
    rho: Vec<f64>,
    rho_dot: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    epoch: Vec<f64>,
    r_obs_x: Vec<f64>,
    r_obs_y: Vec<f64>,
    r_obs_z: Vec<f64>,
    v_obs_x: Vec<f64>,
    v_obs_y: Vec<f64>,
    v_obs_z: Vec<f64>,
    universal_anomaly: Vec<Option<f64>>,
    nis_ema: Vec<Option<f64>>,
}

impl KfStateColumns {
    fn with_capacity(n: usize) -> Self {
        Self {
            ra: Vec::with_capacity(n),
            dec: Vec::with_capacity(n),
            ra_dot: Vec::with_capacity(n),
            dec_dot: Vec::with_capacity(n),
            rho: Vec::with_capacity(n),
            rho_dot: Vec::with_capacity(n),
            covariance: Vec::with_capacity(n),
            epoch: Vec::with_capacity(n),
            r_obs_x: Vec::with_capacity(n),
            r_obs_y: Vec::with_capacity(n),
            r_obs_z: Vec::with_capacity(n),
            v_obs_x: Vec::with_capacity(n),
            v_obs_y: Vec::with_capacity(n),
            v_obs_z: Vec::with_capacity(n),
            universal_anomaly: Vec::with_capacity(n),
            nis_ema: Vec::with_capacity(n),
        }
    }

    fn push(&mut self, kf: &KFStateSnapshot) {
        self.ra.push(kf.state[0]);
        self.dec.push(kf.state[1]);
        self.ra_dot.push(kf.state[2]);
        self.dec_dot.push(kf.state[3]);
        self.rho.push(kf.state[4]);
        self.rho_dot.push(kf.state[5]);
        self.covariance.push(kf.covariance.to_vec());
        self.epoch.push(kf.epoch);
        self.r_obs_x.push(kf.r_obs[0]);
        self.r_obs_y.push(kf.r_obs[1]);
        self.r_obs_z.push(kf.r_obs[2]);
        self.v_obs_x.push(kf.v_obs[0]);
        self.v_obs_y.push(kf.v_obs[1]);
        self.v_obs_z.push(kf.v_obs[2]);
        self.universal_anomaly.push(kf.universal_anomaly);
        self.nis_ema.push(kf.nis_ema);
    }

    /// Consume into the `kf_state`-shaped columns; each table prepends its
    /// own key columns.
    fn into_columns(self) -> Vec<Column> {
        vec![
            Column::new("ra".into(), self.ra),
            Column::new("dec".into(), self.dec),
            Column::new("ra_dot".into(), self.ra_dot),
            Column::new("dec_dot".into(), self.dec_dot),
            Column::new("rho".into(), self.rho),
            Column::new("rho_dot".into(), self.rho_dot),
            Column::new("covariance".into(), to_list_series(self.covariance)),
            Column::new("epoch".into(), self.epoch),
            Column::new("r_obs_x".into(), self.r_obs_x),
            Column::new("r_obs_y".into(), self.r_obs_y),
            Column::new("r_obs_z".into(), self.r_obs_z),
            Column::new("v_obs_x".into(), self.v_obs_x),
            Column::new("v_obs_y".into(), self.v_obs_y),
            Column::new("v_obs_z".into(), self.v_obs_z),
            Column::new("universal_anomaly".into(), self.universal_anomaly),
            Column::new("nis_ema".into(), self.nis_ema),
        ]
    }
}

/// Translate a [`BranchCollection`] into the four [`DataFrame`]s
/// described in [`BranchCollectionDataFrames`], ready to be persisted (e.g.
/// to Parquet) independently of `fink-fat-engine`, which deliberately does
/// not depend on Polars.
///
/// Like the SQL export, the branch tables hold the live branches and the
/// trashed lineages' ([`BranchCollection::published_branches`]).
pub fn to_dataframes(
    branch_collection: &BranchCollection,
) -> Result<BranchCollectionDataFrames, PolarsError> {
    let published: Vec<_> = branch_collection.published_branches().collect();
    let n_branches = published.len();
    let n_track_id_rows: usize = published.iter().map(|b| b.track_ids().len()).sum();
    let n_archived = branch_collection.archived.len();

    // `branches`
    let mut branch_id = Vec::with_capacity(n_branches);
    let mut lineage_id = Vec::with_capacity(n_branches);
    let mut parent_branch_id = Vec::with_capacity(n_branches);
    let mut ancestor_at_scan_horizon = Vec::with_capacity(n_branches);
    let mut ancestor_creation_step = Vec::with_capacity(n_branches);
    let mut last_real_update_step = Vec::with_capacity(n_branches);
    let mut n_real_updates = Vec::with_capacity(n_branches);
    let mut cumulative_llr = Vec::with_capacity(n_branches);
    let mut lineage_designation = Vec::with_capacity(n_branches);
    let mut designation = Vec::with_capacity(n_branches);

    // `kf_state`
    let mut n_steps = Vec::with_capacity(n_branches);
    let mut absolute_magnitude_estimate = Vec::with_capacity(n_branches);
    let mut absolute_magnitude_sample_count = Vec::with_capacity(n_branches);
    let mut kf_state_columns = KfStateColumns::with_capacity(n_branches);

    // `branch_observations`
    let mut obs_branch_id = Vec::with_capacity(n_track_id_rows);
    let mut obs_position = Vec::with_capacity(n_track_id_rows);
    let mut obs_id = Vec::with_capacity(n_track_id_rows);

    for branch in published {
        branch_id.push(branch.branch_id);
        lineage_id.push(branch.lineage_id);
        parent_branch_id.push(branch.parent_branch_id);
        ancestor_at_scan_horizon.push(branch.ancestor_at_scan_horizon);
        ancestor_creation_step.push(branch.ancestor_creation_step as u64);
        last_real_update_step.push(branch.last_real_update_step as u64);
        n_real_updates.push(branch.n_real_updates as u64);
        cumulative_llr.push(branch.cumulative_llr);
        lineage_designation.push(branch.lineage_designation.to_string());
        designation.push(branch.designation().to_string());

        let filter = &branch.filter;

        // Kalman updates consumed: every detection but the first, which only
        // anchors the filter's starting state.
        n_steps.push(filter.track_ids().len().saturating_sub(1) as u64);
        absolute_magnitude_estimate.push(filter.absolute_magnitude_estimate());
        absolute_magnitude_sample_count.push(filter.absolute_magnitude_sample_count());

        for (position, id) in filter.track_ids().iter().enumerate() {
            obs_branch_id.push(branch.branch_id);
            obs_position.push(position as u32);
            obs_id.push(*id);
        }

        kf_state_columns.push(&filter.kf().to_snapshot());
    }

    let mut kf_state_column_list = vec![
        Column::new("branch_id".into(), branch_id.clone()),
        Column::new("n_steps".into(), n_steps),
        Column::new(
            "absolute_magnitude_estimate".into(),
            absolute_magnitude_estimate,
        ),
        Column::new(
            "absolute_magnitude_sample_count".into(),
            absolute_magnitude_sample_count,
        ),
    ];
    kf_state_column_list.extend(kf_state_columns.into_columns());
    let kf_state = DataFrame::new_infer_height(kf_state_column_list)?;

    let branches = DataFrame::new_infer_height(vec![
        Column::new("branch_id".into(), branch_id),
        Column::new("lineage_id".into(), lineage_id),
        Column::new("parent_branch_id".into(), parent_branch_id),
        Column::new("ancestor_at_scan_horizon".into(), ancestor_at_scan_horizon),
        Column::new("ancestor_creation_step".into(), ancestor_creation_step),
        Column::new("last_real_update_step".into(), last_real_update_step),
        Column::new("n_real_updates".into(), n_real_updates),
        Column::new("cumulative_llr".into(), cumulative_llr),
        Column::new("lineage_designation".into(), lineage_designation),
        Column::new("designation".into(), designation),
    ])?;

    let branch_observations = DataFrame::new_infer_height(vec![
        Column::new("branch_id".into(), obs_branch_id),
        Column::new("position".into(), obs_position),
        Column::new("obs_id".into(), obs_id),
    ])?;

    // `archived_trajectories`
    let mut archived_designation = Vec::with_capacity(n_archived);
    let mut archived_lineage_id = Vec::with_capacity(n_archived);
    let mut archived_track_ids = Vec::with_capacity(n_archived);
    let mut archived_cumulative_llr = Vec::with_capacity(n_archived);
    let mut archived_n_real_updates = Vec::with_capacity(n_archived);
    let mut archived_last_real_update_step = Vec::with_capacity(n_archived);
    let mut archived_at_step = Vec::with_capacity(n_archived);
    let mut archived_absolute_magnitude_estimate = Vec::with_capacity(n_archived);
    let mut archived_absolute_magnitude_sample_count = Vec::with_capacity(n_archived);
    let mut archived_kf_state_columns = KfStateColumns::with_capacity(n_archived);

    for trajectory in &branch_collection.archived {
        archived_designation.push(trajectory.designation.to_string());
        archived_lineage_id.push(trajectory.lineage_id);
        archived_track_ids.push(trajectory.track_ids.clone());
        archived_cumulative_llr.push(trajectory.cumulative_llr);
        archived_n_real_updates.push(trajectory.n_real_updates as u64);
        archived_last_real_update_step.push(trajectory.last_real_update_step as u64);
        archived_at_step.push(trajectory.archived_at_step as u64);
        archived_absolute_magnitude_estimate.push(trajectory.absolute_magnitude_estimate);
        archived_absolute_magnitude_sample_count.push(trajectory.absolute_magnitude_sample_count);
        archived_kf_state_columns.push(&trajectory.map_state);
    }

    let mut archived_column_list = vec![
        Column::new("designation".into(), archived_designation),
        Column::new("lineage_id".into(), archived_lineage_id),
        Column::new("track_ids".into(), to_list_series(archived_track_ids)),
        Column::new("cumulative_llr".into(), archived_cumulative_llr),
        Column::new("n_real_updates".into(), archived_n_real_updates),
        Column::new(
            "last_real_update_step".into(),
            archived_last_real_update_step,
        ),
        Column::new("archived_at_step".into(), archived_at_step),
        Column::new(
            "absolute_magnitude_estimate".into(),
            archived_absolute_magnitude_estimate,
        ),
        Column::new(
            "absolute_magnitude_sample_count".into(),
            archived_absolute_magnitude_sample_count,
        ),
    ];
    archived_column_list.extend(archived_kf_state_columns.into_columns());
    let archived_trajectories = DataFrame::new_infer_height(archived_column_list)?;

    Ok(BranchCollectionDataFrames {
        branches,
        branch_observations,
        kf_state,
        archived_trajectories,
    })
}

/// Write every table in `dataframes` to `<output_dir>/<table_name>.parquet`.
pub fn write_parquet_tables(
    dataframes: BranchCollectionDataFrames,
    output_dir: &camino::Utf8Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(output_dir)?;

    let tables: [(&str, DataFrame); 4] = [
        ("branches", dataframes.branches),
        ("branch_observations", dataframes.branch_observations),
        ("kf_state", dataframes.kf_state),
        ("archived_trajectories", dataframes.archived_trajectories),
    ];

    for (name, mut df) in tables {
        let out_path = output_dir.join(format!("{name}.parquet"));
        let file = File::create(&out_path)?;
        ParquetWriter::new(file).finish(&mut df)?;
    }

    Ok(())
}
