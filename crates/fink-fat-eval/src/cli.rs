//! Command line and inputs shared by the evaluation binaries.
//!
//! The evaluation reads the simulated alerts the way `fink-fat stream`
//! does: the stream configuration names the alert dump (a replay source),
//! the engine configuration and the ingestion settings, and every alert goes
//! through the same reading ([`read_records`]) and conversion
//! ([`ingest::convert`], i.e. `photom::io::lsst_alert`: units, astrometric
//! floor, TAI → TT, quality cuts, Rubin observer `X05`). The truth file then
//! gives each alert its simulated object, used as the trajectory id.
//!
//! The observations are handed to photom's Polars loader, which builds the
//! night and trajectory indexes the evaluation iterates on.
//!
//! [`load_data`] reads a Parquet already in photom's Polars schema: the
//! fixtures of the integration tests.

use ahash::AHashMap;
use anyhow::{Context, Result, bail};
use camino::{Utf8Path, Utf8PathBuf};
use clap::Parser;
use fink_fat_engine::engine_config::main_config::EngineConfig;
use fink_fat_stream::{
    StreamConfig, ingest,
    source::{SourceConfig, replay::read_records},
};
use photom::{
    io::{
        lsst_alert::LsstObservation,
        polars::{ContiguousChoice, FromPolarsArgs},
    },
    observation_dataset::ObsDataset,
    observer::{dataset::ObserverId, error_model::ObsErrorModel},
    photometry::Filter,
};
use polars::prelude::*;

/// Arguments shared by the evaluation binaries.
#[derive(Debug, Parser)]
#[command(author, version, about, long_about = None)]
pub struct Cli {
    /// fink-fat stream configuration with a replay source: the alert dump,
    /// the engine configuration and the ingestion settings, read as
    /// `fink-fat stream` reads them. Its paths are relative to the working
    /// directory.
    #[arg(short, long, value_name = "STREAM_CONFIG")]
    pub stream_config: Utf8PathBuf,

    /// Truth of the simulated alerts: Parquet with `diaSourceId` and
    /// `ObjID` (the simulated object of each alert). Alerts it does not list
    /// (false alerts) belong to no trajectory.
    #[arg(short, long, value_name = "TRUTH_FILE")]
    pub truth: Utf8PathBuf,

    /// Path of the output directory if any results should be saved on disk.
    #[arg(short, long, value_name = "OUTPUT_DIR")]
    pub output_result: Option<Utf8PathBuf>,

    /// Parquet whose `true_a_au` / `true_q_au` columns give the orbital
    /// population of each trajectory, for the per-population metrics. If
    /// omitted, every trajectory is of an unknown population.
    #[arg(long, value_name = "GROUND_TRUTH_FILE")]
    pub ground_truth: Option<Utf8PathBuf>,

    /// Override every observation's RA and Dec errors (arcsec) with this
    /// single value, to sweep astrometric-noise assumptions without
    /// regenerating the alerts.
    #[arg(long, value_name = "ARCSEC")]
    pub override_obs_error_arcsec: Option<f64>,
}

/// What the evaluation runs on.
pub struct EvalInputs {
    /// The engine configuration the stream configuration names.
    pub engine_config: EngineConfig,
    /// The converted alerts, indexed by night (contiguous) and by
    /// trajectory (simulated object).
    pub dataset: ObsDataset,
}

impl Cli {
    /// Load the engine configuration and the alerts (see the
    /// [module doc](self)).
    ///
    /// # Errors
    /// The stream or engine configuration does not load or validate, the
    /// source is not a replay, or the alert or truth Parquet cannot be read.
    pub fn load_inputs(&self) -> Result<EvalInputs> {
        let stream_config = StreamConfig::load(&self.stream_config)
            .with_context(|| format!("loading {}", self.stream_config))?;
        stream_config.validate()?;
        let engine_config = fink_fat_io::config::load_engine_config(&stream_config.engine_config)
            .context("failed to load engine config")?;
        let SourceConfig::Replay(replay) = &stream_config.source else {
            bail!("{}: the source must be a replay", self.stream_config);
        };

        let truth = read_truth(&self.truth, &replay.path)?;
        let frame =
            LazyFrame::scan_parquet(replay.path.as_str().into(), ScanArgsParquet::default())
                .with_context(|| format!("scanning {}", replay.path))?;
        let records = read_records(frame, &replay.columns, replay.latency)?;

        let (n_read, n_null_rows) = (records.records.len(), records.n_null_rows);
        let (mut n_rejected, mut n_with_truth) = (0usize, 0usize);
        let mut columns = Columns::with_capacity(n_read);
        for record in &records.records {
            let Ok(converted) = ingest::convert(
                record,
                &stream_config.ingest.quality_cuts,
                &stream_config.ingest.conversion,
            ) else {
                n_rejected += 1;
                continue;
            };
            let traj = truth.get(&record.dia_source_id).cloned();
            n_with_truth += usize::from(traj.is_some());
            columns.push(&converted.observation, traj)?;
        }
        drop(records);
        if let Some(arcsec) = self.override_obs_error_arcsec {
            let rad = (arcsec / 3600.0).to_radians();
            columns.ra_err.fill(rad);
            columns.dec_err.fill(rad);
        }

        let dataset = ObsDataset::from_polars(
            &columns.into_frame()?,
            FromPolarsArgs {
                error_model: Some(stream_config.ingest.error_model),
                do_rechunk: Some(true),
                contiguous_choice: Some(ContiguousChoice::ContiguousNight),
            },
        )?;
        eprintln!(
            "{n_read} alerts read ({n_null_rows} null rows), {n_rejected} rejected by ingestion, \
             {} kept, {n_with_truth} of a simulated object",
            n_read - n_rejected
        );
        Ok(EvalInputs {
            engine_config,
            dataset,
        })
    }
}

/// `diaSourceId → ObjID` of the alerts of the dump `alerts`, from the truth
/// file `truth`.
fn read_truth(truth: &Utf8Path, alerts: &Utf8Path) -> Result<AHashMap<i64, String>> {
    let ids = LazyFrame::scan_parquet(alerts.as_str().into(), ScanArgsParquet::default())?
        .select([col("diaSourceId")]);
    let df = LazyFrame::scan_parquet(truth.as_str().into(), ScanArgsParquet::default())
        .with_context(|| format!("scanning {truth}"))?
        .select([col("diaSourceId"), col("ObjID")])
        .join(
            ids,
            [col("diaSourceId")],
            [col("diaSourceId")],
            JoinArgs::new(JoinType::Inner),
        )
        .collect()
        .with_context(|| format!("reading {truth}"))?;
    let id = df.column("diaSourceId")?.i64()?;
    let object = df.column("ObjID")?.str()?;
    Ok(id
        .into_iter()
        .zip(object)
        .filter_map(|(id, object)| Some((id?, object?.to_string())))
        .collect())
}

/// The columns of photom's Polars schema, filled observation by observation.
struct Columns {
    id: Vec<u64>,
    ra: Vec<f64>,
    ra_err: Vec<f64>,
    dec: Vec<f64>,
    dec_err: Vec<f64>,
    magnitude: Vec<f64>,
    mag_err: Vec<f64>,
    filter: Vec<u32>,
    mjd_tt: Vec<f64>,
    mpc_code_obs: Vec<String>,
    night_id: Vec<u32>,
    traj_id: Vec<Option<String>>,
}

impl Columns {
    fn with_capacity(n: usize) -> Self {
        Self {
            id: Vec::with_capacity(n),
            ra: Vec::with_capacity(n),
            ra_err: Vec::with_capacity(n),
            dec: Vec::with_capacity(n),
            dec_err: Vec::with_capacity(n),
            magnitude: Vec::with_capacity(n),
            mag_err: Vec::with_capacity(n),
            filter: Vec::with_capacity(n),
            mjd_tt: Vec::with_capacity(n),
            mpc_code_obs: Vec::with_capacity(n),
            night_id: Vec::with_capacity(n),
            traj_id: Vec::with_capacity(n),
        }
    }

    /// Append `observation`, of the simulated object `traj` if any.
    fn push(&mut self, observation: &LsstObservation, traj: Option<String>) -> Result<()> {
        let input = &observation.input;
        let Filter::Int(filter) = input.photometry.filter else {
            bail!(
                "observation {}: an LSST band converts to an integer filter",
                input.id
            );
        };
        let Some(ObserverId::MpcCode(code)) = input.observer else {
            bail!(
                "observation {}: an LSST alert is observed from X05",
                input.id
            );
        };
        self.id.push(input.id);
        self.ra.push(input.equ_coord.ra);
        self.ra_err.push(input.equ_coord.ra_error);
        self.dec.push(input.equ_coord.dec);
        self.dec_err.push(input.equ_coord.dec_error);
        self.magnitude.push(input.photometry.magnitude);
        self.mag_err.push(input.photometry.error);
        self.filter.push(filter);
        self.mjd_tt.push(input.mjd_tt);
        self.mpc_code_obs
            .push(String::from_utf8_lossy(&code).into_owned());
        self.night_id.push(observation.night_id.0);
        self.traj_id.push(traj);
        Ok(())
    }

    /// The frame photom's Polars loader reads.
    fn into_frame(self) -> Result<DataFrame> {
        let height = self.id.len();
        Ok(DataFrame::new(
            height,
            vec![
                Column::new("id".into(), self.id),
                Column::new("ra".into(), self.ra),
                Column::new("ra_err".into(), self.ra_err),
                Column::new("dec".into(), self.dec),
                Column::new("dec_err".into(), self.dec_err),
                Column::new("magnitude".into(), self.magnitude),
                Column::new("mag_err".into(), self.mag_err),
                Column::new("filter".into(), self.filter),
                Column::new("mjd_tt".into(), self.mjd_tt),
                Column::new("mpc_code_obs".into(), self.mpc_code_obs),
                Column::new("night_id".into(), self.night_id),
                Column::new("traj_id".into(), self.traj_id),
            ],
        )?)
    }
}

/// Load a Parquet already in photom's Polars schema (the integration-test
/// fixtures), optionally overriding every observation's `ra_err`/`dec_err`
/// with one value in arcsec.
///
/// # Panics
/// The file cannot be read or is not in photom's schema.
pub fn load_data(
    parquet_path: impl AsRef<Utf8Path>,
    override_obs_error_arcsec: Option<f64>,
) -> ObsDataset {
    let path = parquet_path.as_ref().as_str();
    let args = ScanArgsParquet {
        rechunk: true,
        ..Default::default()
    };
    let mut lf = LazyFrame::scan_parquet(path.into(), args).expect("scan_parquet must succeed");

    if let Some(arcsec) = override_obs_error_arcsec {
        let err_rad = (arcsec / 3600.0).to_radians();
        lf = lf.with_columns([lit(err_rad).alias("ra_err"), lit(err_rad).alias("dec_err")]);
    }

    ObsDataset::from_lazy(
        lf,
        FromPolarsArgs {
            do_rechunk: Some(true),
            error_model: Some(ObsErrorModel::FCCT14),
            contiguous_choice: Some(ContiguousChoice::ContiguousNight),
        },
    )
    .expect("from_lazy must succeed for a Parquet in photom's schema")
}
