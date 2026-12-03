//! Read the raw observation Parquet (candid-keyed ZTF/LSST alerts, the same
//! file given to `fink-fat track --alerts`) that feeds the `observations`
//! table.
//!
//! This is the only input `convert --format sql` reads from a file: the rows
//! themselves, their encoding and the `COPY` into Postgres live in
//! [`fink_fat_sql`], which takes rows rather than a path so the streaming
//! binary can feed it observations from the alert stream instead.

use camino::Utf8Path;
use polars::prelude::*;

use fink_fat_sql::{Survey, rows::ObservationRow};

/// Reads every row of `path` into a [`Vec<ObservationRow>`].
///
/// # Arguments
///
/// * `path` — a parquet file shaped like `sso_dataset_eval.parquet`:
///   `night_id`, `id`, `objectId`, `magnitude`, `mag_err`, `filter`,
///   `mpc_code_obs`, `ra`, `ra_err`, `dec`, `dec_err`, `mjd_tt`, plus a
///   `traj_id` column that is ignored (see [`ObservationRow`]'s doc
///   comment). Both surveys' prep scripts write the same names: `id` is the
///   source (ZTF `candid` / LSST `diaSourceId`) and `objectId` the object
///   Fink indexes it by (ZTF `objectId` / LSST `diaObjectId`) — so there is
///   deliberately no survey-conditional column name to resolve here; only
///   `mpc_code_obs`'s *value* differs (`"I41"` vs `"X05"`), which gives each
///   row its [`Survey`] ([`Survey::from_code_obs`]).
///
/// # Returns
///
/// One [`ObservationRow`] per row of `path`, in file order.
///
/// # Errors
///
/// The file failing to open/parse as the expected schema (via [`polars`]),
/// a null `objectId`/`mpc_code_obs` value (both are `NOT NULL` columns on
/// `observations` and have no sensible default), or an `mpc_code_obs` of
/// no known survey.
pub fn read_observation_rows(
    path: &Utf8Path,
) -> Result<Vec<ObservationRow>, Box<dyn std::error::Error>> {
    let mut df =
        LazyFrame::scan_parquet(path.as_str().into(), ScanArgsParquet::default())?.collect()?;
    df.rechunk_mut();

    let id = df
        .column("id")?
        .as_materialized_series()
        .u64()?
        .cont_slice()?;
    let night_id = df
        .column("night_id")?
        .as_materialized_series()
        .u32()?
        .cont_slice()?;
    let object_id = df.column("objectId")?.as_materialized_series().str()?;
    let magnitude = df
        .column("magnitude")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let mag_err = df
        .column("mag_err")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let filter = df
        .column("filter")?
        .as_materialized_series()
        .u8()?
        .cont_slice()?;
    let mpc_code_obs = df.column("mpc_code_obs")?.as_materialized_series().str()?;
    let ra = df
        .column("ra")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let ra_err = df
        .column("ra_err")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let dec = df
        .column("dec")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let dec_err = df
        .column("dec_err")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;
    let mjd_tt = df
        .column("mjd_tt")?
        .as_materialized_series()
        .f64()?
        .cont_slice()?;

    let n = df.height();
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let code_obs = mpc_code_obs
            .get(i)
            .ok_or("null mpc_code_obs in observation parquet")?;
        rows.push(ObservationRow {
            id: id[i] as i64,
            night_id: night_id[i] as i64,
            object_id: object_id
                .get(i)
                .ok_or("null objectId in observation parquet")?
                .to_string(),
            magnitude: magnitude[i],
            mag_err: mag_err[i],
            filter: filter[i] as i16,
            mpc_code_obs: code_obs.to_string(),
            ra: ra[i],
            ra_err: ra_err[i],
            dec: dec[i],
            dec_err: dec_err[i],
            mjd_tt: mjd_tt[i],
            survey: Survey::from_code_obs(code_obs).ok_or_else(|| {
                format!(
                    "mpc_code_obs `{code_obs}` names no known survey (expected {} or {})",
                    Survey::Ztf.mpc_code(),
                    Survey::Lsst.mpc_code()
                )
            })?,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use camino::Utf8PathBuf;
    use tempfile::TempDir;

    /// A two-row observation parquet whose rows have MPC codes `codes`,
    /// written under `dir`.
    fn write_parquet(dir: &TempDir, codes: [&str; 2]) -> Utf8PathBuf {
        let mut df = df![
            "night_id" => [1_u32, 1],
            "id" => [11_u64, 12],
            "objectId" => ["obj_a", "obj_b"],
            "magnitude" => [20.0_f64, 20.5],
            "mag_err" => [0.1_f64, 0.1],
            "filter" => [2_u8, 1],
            "mpc_code_obs" => codes,
            "ra" => [1.0_f64, 1.1],
            "ra_err" => [1e-6_f64, 1e-6],
            "dec" => [0.5_f64, 0.6],
            "dec_err" => [1e-6_f64, 1e-6],
            "mjd_tt" => [61_000.1_f64, 61_000.2],
        ]
        .unwrap();
        let path = Utf8PathBuf::from_path_buf(dir.path().join("observations.parquet")).unwrap();
        ParquetWriter::new(std::fs::File::create(&path).unwrap())
            .finish(&mut df)
            .unwrap();
        path
    }

    #[test]
    fn each_row_gets_the_survey_of_its_mpc_code() {
        let dir = TempDir::new().unwrap();
        let codes = [Survey::Ztf.mpc_code(), Survey::Lsst.mpc_code()];
        let rows = read_observation_rows(&write_parquet(&dir, codes)).unwrap();
        let read: Vec<(i64, &str, Survey)> = rows
            .iter()
            .map(|row| (row.id, row.object_id.as_str(), row.survey))
            .collect();
        assert_eq!(
            read,
            vec![(11, "obj_a", Survey::Ztf), (12, "obj_b", Survey::Lsst)],
            "`id` and `objectId` are carried unchanged"
        );
    }

    #[test]
    fn an_mpc_code_of_no_known_survey_is_an_error() {
        let dir = TempDir::new().unwrap();
        let path = write_parquet(&dir, [Survey::Lsst.mpc_code(), "500"]);
        let error = read_observation_rows(&path).unwrap_err().to_string();
        assert!(error.contains("`500`"), "{error}");
    }
}
