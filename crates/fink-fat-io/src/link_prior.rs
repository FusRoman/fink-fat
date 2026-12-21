//! The link-prior file of the intra-night seeding: read at start-up, written
//! by `fink-fat-eval prior calibrate`.
//!
//! The format is the engine's
//! ([`fink_fat_engine::seeding::intra_night::prior_file`]); this module
//! only moves the bytes.

use std::{fs::File, io::Write};

use camino::{Utf8Path, Utf8PathBuf};
use fink_fat_engine::seeding::intra_night::{
    IntraNightConfig, LinkPriorFile, decode_link_prior, encode_link_prior,
};

use crate::{
    error::{IoError, Result},
    snapshot::sync_parent_dir,
};

/// Read and decode the link-prior file at `path`.
///
/// # Errors
///
/// [`IoError::File`] when the file cannot be read, [`IoError::LinkPrior`]
/// when it is not a link prior of this build.
pub fn read(path: &Utf8Path) -> Result<LinkPriorFile> {
    let bytes = std::fs::read(path).map_err(IoError::file(path))?;
    decode_link_prior(&bytes).map_err(IoError::link_prior(path))
}

/// Durably write `file` to `path`: a temporary file next to it, fsync, then
/// an atomic rename.
///
/// # Errors
///
/// [`IoError::LinkPrior`] when encoding fails, [`IoError::File`] when
/// creating, writing, syncing or renaming a file fails.
pub fn write(path: &Utf8Path, file: &LinkPriorFile) -> Result<()> {
    let bytes = encode_link_prior(file).map_err(IoError::link_prior(path))?;
    let tmp_path = Utf8PathBuf::from(format!("{path}.tmp"));
    let mut tmp = File::create(&tmp_path).map_err(IoError::file(&tmp_path))?;
    tmp.write_all(&bytes).map_err(IoError::file(&tmp_path))?;
    tmp.sync_all().map_err(IoError::file(&tmp_path))?;
    drop(tmp);
    std::fs::rename(&tmp_path, path).map_err(IoError::file(path))?;
    sync_parent_dir(path)
}

/// The link prior the configuration `config` names, if it names one
/// (`prior_file`).
///
/// # Errors
///
/// See [`read`].
pub fn load_for(config: &IntraNightConfig) -> Result<Option<LinkPriorFile>> {
    config.prior_file.as_deref().map(read).transpose()
}

#[cfg(test)]
mod tests {
    use fink_fat_engine::seeding::intra_night::{PriorCalibration, PriorProvenance};
    use tempfile::TempDir;

    use super::*;

    fn prior_file() -> LinkPriorFile {
        let prior = PriorCalibration::new(0.01, 0.2).finish();
        LinkPriorFile {
            provenance: PriorProvenance {
                source: "test".into(),
                calibrated_on: "nothing".into(),
                slow_limit: 0.01,
                max_dt: 0.2,
                n_pairs_all: prior.all.n_pairs(),
                n_pairs_fast: prior.fast.n_pairs(),
            },
            prior,
        }
    }

    #[test]
    fn a_written_file_reads_back() {
        let dir = TempDir::new().unwrap();
        let path = Utf8PathBuf::from_path_buf(dir.path().join("prior.ffllr")).unwrap();
        write(&path, &prior_file()).unwrap();
        assert_eq!(read(&path).unwrap(), prior_file());
        let config = IntraNightConfig {
            prior_file: Some(path.clone()),
            ..IntraNightConfig::default()
        };
        assert_eq!(load_for(&config).unwrap(), Some(prior_file()));
        assert_eq!(load_for(&IntraNightConfig::default()).unwrap(), None);
    }

    #[test]
    fn errors_name_the_file() {
        let dir = TempDir::new().unwrap();
        let path = Utf8PathBuf::from_path_buf(dir.path().join("not_a_prior")).unwrap();
        std::fs::write(&path, b"hello, world, this is not it").unwrap();
        match read(&path).unwrap_err() {
            IoError::LinkPrior { path: p, .. } => assert_eq!(p, path),
            other => panic!("unexpected {other:?}"),
        }
        let missing = Utf8PathBuf::from("/nonexistent/prior.ffllr");
        assert!(matches!(read(&missing), Err(IoError::File { .. })));
    }
}
