//! The link-prior file: a [`LinkPrior`] with its provenance, versioned.
//!
//! The intra-night link likelihood ([`super::prior`]) needs tables learned
//! on a simulation. They are computed once, by `fink-fat-eval prior
//! calibrate`, written to a file, and loaded at start-up like the
//! ephemerides (`seeding.intra_night.prior_file` in the engine
//! configuration).
//!
//! # Format
//!
//! A [`LINK_PRIOR_HEADER_LEN`]-byte header — the [`LINK_PRIOR_MAGIC`], the
//! format version ([`LINK_PRIOR_VERSION`], little-endian `u32`) and zero
//! padding — then the rkyv encoding of the tables and their
//! [`PriorProvenance`]. A file of another version, or without the magic, is
//! refused: recalibrate it with the matching `fink-fat-eval`.
//!
//! Only the encoding lives here: reading and writing the file is
//! `fink_fat_io::link_prior`.

use rkyv::{Archive, Deserialize, Serialize};

use crate::seeding::intra_night::prior::{LinkPrior, Population, PopulationError};

/// First bytes of every link-prior file.
pub const LINK_PRIOR_MAGIC: [u8; 8] = *b"FFATLLRP";

/// Format version written and read by this build, the only one it reads.
pub const LINK_PRIOR_VERSION: u32 = 1;

/// Byte length of the header: magic, version, padding.
pub const LINK_PRIOR_HEADER_LEN: usize = 16;

/// Where the tables of a link prior come from.
#[derive(Clone, Debug, PartialEq, Archive, Serialize, Deserialize)]
pub struct PriorProvenance {
    /// The simulation or run the tables were learned on, as given to the
    /// calibration tool (e.g. its directory).
    pub source: String,
    /// Which part of it: nights, objects, cuts (free text).
    pub calibrated_on: String,
    /// Speed (rad/day) above which an object counted in the fast
    /// population.
    pub slow_limit: f64,
    /// Longest gap (days) of the calibration pairs.
    pub max_dt: f64,
    /// Calibration pairs of every object.
    pub n_pairs_all: f64,
    /// Calibration pairs of the fast objects.
    pub n_pairs_fast: f64,
}

/// The tables of one population, as stored.
#[derive(Clone, Debug, PartialEq, Archive, Serialize, Deserialize)]
struct StoredPopulation {
    ln_velocity: Vec<f64>,
    ln_dmag: Vec<f64>,
    n_pairs: f64,
}

impl StoredPopulation {
    fn of(population: &Population) -> Self {
        Self {
            ln_velocity: population.ln_velocity().to_vec(),
            ln_dmag: population.ln_dmag().to_vec(),
            n_pairs: population.n_pairs(),
        }
    }

    fn into_population(self) -> Result<Population, PopulationError> {
        Population::from_tables(self.ln_velocity, self.ln_dmag, self.n_pairs)
    }
}

/// The payload of a link-prior file.
#[derive(Clone, Debug, PartialEq, Archive, Serialize, Deserialize)]
struct StoredPrior {
    provenance: PriorProvenance,
    all: StoredPopulation,
    fast: StoredPopulation,
}

/// A link prior and where it comes from: the content of a link-prior file.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkPriorFile {
    /// Where the tables come from.
    pub provenance: PriorProvenance,
    /// The tables.
    pub prior: LinkPrior,
}

/// Why bytes are not a link-prior file of this build.
#[derive(Debug, thiserror::Error)]
pub enum LinkPriorFileError {
    /// The bytes do not start with the magic.
    #[error("not a fink-fat link prior (no FFATLLRP header)")]
    NotALinkPrior,
    /// The bytes stop inside the header.
    #[error("link-prior header is truncated")]
    TruncatedHeader,
    /// Another format version than this build's.
    #[error(
        "unsupported link-prior format version {0} (this build reads version \
         {LINK_PRIOR_VERSION}); recalibrate it with `fink-fat-eval prior calibrate`"
    )]
    UnsupportedVersion(u32),
    /// The rkyv payload failed to serialize.
    #[error("link-prior encoding failed: {0}")]
    Encode(String),
    /// The rkyv payload failed validation or deserialization.
    #[error("link-prior decoding failed: {0}")]
    Decode(String),
    /// The tables do not have the format's shape.
    #[error("link-prior tables are invalid: {0}")]
    Tables(#[from] PopulationError),
}

/// The bytes of a link-prior file.
///
/// # Errors
///
/// [`LinkPriorFileError::Encode`] when rkyv fails to serialize the tables.
pub fn encode_link_prior(file: &LinkPriorFile) -> Result<Vec<u8>, LinkPriorFileError> {
    let stored = StoredPrior {
        provenance: file.provenance.clone(),
        all: StoredPopulation::of(&file.prior.all),
        fast: StoredPopulation::of(&file.prior.fast),
    };
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&stored)
        .map_err(|e| LinkPriorFileError::Encode(e.to_string()))?;
    let mut bytes = Vec::with_capacity(LINK_PRIOR_HEADER_LEN + payload.len());
    bytes.extend_from_slice(&LINK_PRIOR_MAGIC);
    bytes.extend_from_slice(&LINK_PRIOR_VERSION.to_le_bytes());
    bytes.resize(LINK_PRIOR_HEADER_LEN, 0);
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

/// The link prior of the bytes of a link-prior file.
///
/// # Errors
///
/// [`LinkPriorFileError::NotALinkPrior`] without the magic,
/// [`LinkPriorFileError::TruncatedHeader`] when the bytes stop inside the
/// header, [`LinkPriorFileError::UnsupportedVersion`] for another version,
/// [`LinkPriorFileError::Decode`] for a corrupt payload and
/// [`LinkPriorFileError::Tables`] for tables of the wrong shape.
pub fn decode_link_prior(bytes: &[u8]) -> Result<LinkPriorFile, LinkPriorFileError> {
    if !bytes.starts_with(&LINK_PRIOR_MAGIC) {
        return Err(LinkPriorFileError::NotALinkPrior);
    }
    if bytes.len() < LINK_PRIOR_HEADER_LEN {
        return Err(LinkPriorFileError::TruncatedHeader);
    }
    let version_bytes = &bytes[LINK_PRIOR_MAGIC.len()..LINK_PRIOR_MAGIC.len() + 4];
    let version = u32::from_le_bytes(version_bytes.try_into().expect("4-byte slice"));
    if version != LINK_PRIOR_VERSION {
        return Err(LinkPriorFileError::UnsupportedVersion(version));
    }
    // The payload is a few kilobytes: copy it to an aligned buffer rather
    // than rely on the caller's alignment.
    let mut payload = rkyv::util::AlignedVec::<16>::new();
    payload.extend_from_slice(&bytes[LINK_PRIOR_HEADER_LEN..]);
    let stored = rkyv::from_bytes::<StoredPrior, rkyv::rancor::Error>(&payload)
        .map_err(|e| LinkPriorFileError::Decode(e.to_string()))?;
    Ok(LinkPriorFile {
        provenance: stored.provenance,
        prior: LinkPrior {
            all: stored.all.into_population()?,
            fast: stored.fast.into_population()?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seeding::intra_night::prior::{N_DMAG_BINS, N_SPEED_BINS, PriorCalibration};

    fn file() -> LinkPriorFile {
        let prior = PriorCalibration::new(0.01, 0.2).finish();
        LinkPriorFile {
            provenance: PriorProvenance {
                source: "runs/test".into(),
                calibrated_on: "even nights".into(),
                slow_limit: 0.01,
                max_dt: 0.2,
                n_pairs_all: prior.all.n_pairs(),
                n_pairs_fast: prior.fast.n_pairs(),
            },
            prior,
        }
    }

    #[test]
    fn a_file_round_trips() {
        let original = file();
        let bytes = encode_link_prior(&original).unwrap();
        assert_eq!(&bytes[..8], b"FFATLLRP");
        assert_eq!(decode_link_prior(&bytes).unwrap(), original);
    }

    #[test]
    fn foreign_old_and_corrupt_bytes_are_refused() {
        let mut bytes = encode_link_prior(&file()).unwrap();
        assert!(matches!(
            decode_link_prior(b"FFATSNAP........"),
            Err(LinkPriorFileError::NotALinkPrior)
        ));
        assert!(matches!(
            decode_link_prior(&bytes[..10]),
            Err(LinkPriorFileError::TruncatedHeader)
        ));
        let truncated = &bytes[..bytes.len() - 8];
        assert!(matches!(
            decode_link_prior(truncated),
            Err(LinkPriorFileError::Decode(_))
        ));
        bytes[8] = 2;
        assert!(matches!(
            decode_link_prior(&bytes),
            Err(LinkPriorFileError::UnsupportedVersion(2))
        ));
    }

    #[test]
    fn tables_of_the_wrong_shape_are_refused() {
        let mut stored = StoredPrior {
            provenance: file().provenance,
            all: StoredPopulation::of(&file().prior.all),
            fast: StoredPopulation::of(&file().prior.fast),
        };
        assert_eq!(stored.all.ln_velocity.len(), N_SPEED_BINS);
        assert_eq!(stored.all.ln_dmag.len(), N_DMAG_BINS);
        stored.fast.ln_dmag.pop();
        let mut bytes = LINK_PRIOR_MAGIC.to_vec();
        bytes.extend_from_slice(&LINK_PRIOR_VERSION.to_le_bytes());
        bytes.resize(LINK_PRIOR_HEADER_LEN, 0);
        bytes.extend_from_slice(&rkyv::to_bytes::<rkyv::rancor::Error>(&stored).unwrap());
        assert!(matches!(
            decode_link_prior(&bytes),
            Err(LinkPriorFileError::Tables(_))
        ));
    }
}
