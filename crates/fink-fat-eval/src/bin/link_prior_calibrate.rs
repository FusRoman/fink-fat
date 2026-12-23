//! Calibrate the intra-night link prior on a simulation, and write the
//! link-prior file the engine loads (`seeding.intra_night.prior_file`).
//!
//! Inputs: the simulated alerts (Rubin `DiaSource` columns) and their truth
//! (`diaSourceId` → `ObjID`), joined on `diaSourceId`. Every alert is
//! converted exactly as the stream converts it
//! (`photom::io::lsst_alert::dia_source_to_observation`); alerts it rejects
//! are skipped and counted.
//!
//! On the selected nights (by default the even ones, so that the odd ones
//! remain a fair test), the calibration counts:
//!
//! - the magnitude of every detection (the chance term of `|Δm|`);
//! - the first two detections of every true object in each night (the speed
//!   density and the same-object term of `|Δm|`).
//!
//! The first pass of `--config`'s `seeding.intra_night` sets the speed that
//! separates the fast population and the longest gap of a counted pair.
//!
//! ```text
//! link_prior_calibrate --alerts run/alerts/alerts.parquet \
//!     --truth run/alerts/truth.parquet --config engine_config.yaml \
//!     --out link_prior.ffllr
//! ```

use anyhow::{Context, Result, bail};
use camino::Utf8PathBuf;
use clap::{Parser, ValueEnum};
use fink_fat_engine::seeding::intra_night::{LinkPriorFile, PriorCalibration, PriorProvenance};
use photom::{
    coordinates::equatorial::EquCoord,
    io::lsst_alert::{DiaSourceRecord, LsstConversionParams, dia_source_to_observation},
};
use polars::prelude::*;

/// Which nights calibrate the prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Nights {
    /// Nights of even MJD.
    Even,
    /// Nights of odd MJD.
    Odd,
    /// Every night.
    All,
}

impl Nights {
    fn keeps(self, night: u32) -> bool {
        match self {
            Self::Even => night.is_multiple_of(2),
            Self::Odd => !night.is_multiple_of(2),
            Self::All => true,
        }
    }
}

#[derive(Debug, Parser)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Simulated alerts: Parquet with the Rubin `DiaSource` columns
    /// (`diaSourceId`, `visit`, `midpointMjdTai`, `ra`, `dec`, `raErr`,
    /// `decErr`, `psfFlux`, `psfFluxErr`, `band`).
    #[arg(long)]
    alerts: Utf8PathBuf,

    /// Truth: Parquet with `diaSourceId` and `ObjID`.
    #[arg(long)]
    truth: Utf8PathBuf,

    /// Engine configuration, for `seeding.intra_night` (defaults without).
    #[arg(long)]
    config: Option<Utf8PathBuf>,

    /// The link-prior file to write.
    #[arg(long)]
    out: Utf8PathBuf,

    /// Which nights calibrate the prior.
    #[arg(long, value_enum, default_value_t = Nights::Even)]
    nights: Nights,
}

/// One detection, reduced to what the calibration needs.
#[derive(Clone, Copy)]
struct Detection {
    mjd_tt: f64,
    coord: EquCoord,
    magnitude: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let intra_night = match &args.config {
        Some(path) => {
            fink_fat_io::config::load_engine_config(path)
                .with_context(|| format!("loading {path}"))?
                .seeding
                .intra_night
        }
        None => Default::default(),
    };
    let mut calibration = PriorCalibration::for_config(&intra_night);

    let frame = read_alerts(&args)?;
    let column = |name: &str| frame.column(name).with_context(|| format!("column {name}"));
    let id = column("diaSourceId")?.i64()?;
    let visit = column("visit")?.i64()?;
    let mjd = column("midpointMjdTai")?.f64()?;
    let ra = column("ra")?.f64()?;
    let dec = column("dec")?.f64()?;
    let ra_err = column("raErr")?.f32()?;
    let dec_err = column("decErr")?.f32()?;
    let flux = column("psfFlux")?.f32()?;
    let flux_err = column("psfFluxErr")?.f32()?;
    let band = column("band")?.str()?;
    let object = column("ObjID")?.str()?;

    // The first two detections of each (night, object), and every
    // magnitude of the kept nights.
    let params = LsstConversionParams::default();
    let mut object_index: ahash::AHashMap<&str, u32> = ahash::AHashMap::new();
    let mut first_two: ahash::AHashMap<(u32, u32), [Option<Detection>; 2]> = ahash::AHashMap::new();
    let (mut rejected, mut skipped_nights) = (0usize, 0usize);
    for i in 0..frame.height() {
        let (Some(dia_source_id), Some(visit), Some(mjd), Some(ra), Some(dec)) =
            (id.get(i), visit.get(i), mjd.get(i), ra.get(i), dec.get(i))
        else {
            rejected += 1;
            continue;
        };
        let (Some(ra_err), Some(dec_err), Some(flux), Some(flux_err), Some(band), Some(name)) = (
            ra_err.get(i),
            dec_err.get(i),
            flux.get(i),
            flux_err.get(i),
            band.get(i),
            object.get(i),
        ) else {
            rejected += 1;
            continue;
        };
        let record = DiaSourceRecord {
            dia_source_id,
            visit,
            midpoint_mjd_tai: mjd,
            ra_deg: ra,
            dec_deg: dec,
            ra_err_deg: ra_err,
            dec_err_deg: dec_err,
            psf_flux_njy: flux,
            psf_flux_err_njy: flux_err,
            band,
        };
        let Ok(observation) = dia_source_to_observation(&record, &params) else {
            rejected += 1;
            continue;
        };
        let night = observation.night_id.0;
        if !args.nights.keeps(night) {
            skipped_nights += 1;
            continue;
        }
        let input = observation.input;
        let detection = Detection {
            mjd_tt: input.mjd_tt,
            coord: input.equ_coord,
            magnitude: input.photometry.magnitude,
        };
        calibration.add_magnitude(detection.magnitude);
        let next = object_index.len() as u32;
        let object = *object_index.entry(name).or_insert(next);
        let slots = first_two.entry((night, object)).or_default();
        // Keep the two earliest, the earlier first; ties keep input order.
        match slots {
            [None, _] => slots[0] = Some(detection),
            [Some(a), _] if detection.mjd_tt < a.mjd_tt => {
                slots[1] = slots[0];
                slots[0] = Some(detection);
            }
            [_, None] => slots[1] = Some(detection),
            [_, Some(b)] if detection.mjd_tt < b.mjd_tt => slots[1] = Some(detection),
            _ => {}
        }
    }

    let mut pairs = 0usize;
    for [first, second] in first_two.values() {
        if let (Some(a), Some(b)) = (first, second) {
            calibration.add_pair(
                b.mjd_tt - a.mjd_tt,
                a.coord.angular_separation(&b.coord),
                b.magnitude - a.magnitude,
            );
            pairs += 1;
        }
    }
    if pairs == 0 {
        bail!("no object has two detections in the selected nights");
    }

    let prior = calibration.finish();
    let file = LinkPriorFile {
        provenance: PriorProvenance {
            source: format!("{} + {}", args.alerts, args.truth),
            calibrated_on: format!(
                "{:?} nights: first pair of each true object, every detection's magnitude",
                args.nights
            )
            .to_lowercase(),
            slow_limit: calibration.slow_limit(),
            max_dt: calibration.max_dt(),
            n_pairs_all: prior.all.n_pairs(),
            n_pairs_fast: prior.fast.n_pairs(),
        },
        prior,
    };
    fink_fat_io::link_prior::write(&args.out, &file)
        .with_context(|| format!("writing {}", args.out))?;
    println!(
        "{}: {} object-nights with two detections or more, {:.0} pairs within max_dt \
         ({:.0} fast), {} alerts rejected, {} alerts of other nights",
        args.out,
        pairs,
        file.provenance.n_pairs_all,
        file.provenance.n_pairs_fast,
        rejected,
        skipped_nights
    );
    Ok(())
}

/// The alerts joined with their truth object.
fn read_alerts(args: &Args) -> Result<DataFrame> {
    let alerts = LazyFrame::scan_parquet(args.alerts.as_str().into(), ScanArgsParquet::default())
        .with_context(|| format!("scanning {}", args.alerts))?
        .select([
            col("diaSourceId"),
            col("visit"),
            col("midpointMjdTai"),
            col("ra"),
            col("dec"),
            col("raErr"),
            col("decErr"),
            col("psfFlux"),
            col("psfFluxErr"),
            col("band"),
        ]);
    let truth = LazyFrame::scan_parquet(args.truth.as_str().into(), ScanArgsParquet::default())
        .with_context(|| format!("scanning {}", args.truth))?
        .select([col("diaSourceId"), col("ObjID")]);
    alerts
        .join(
            truth,
            [col("diaSourceId")],
            [col("diaSourceId")],
            JoinArgs::new(JoinType::Inner),
        )
        .collect()
        .context("joining the alerts with their truth")
}
