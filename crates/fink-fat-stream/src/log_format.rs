//! Format versions of the driver's on-disk logs (the night journal and the
//! SQL outbox).
//!
//! # Why in the filename
//!
//! Both logs are [`framed_log`](fink_fat_engine::framed_log)s of `rkyv`
//! frames, which are not self-describing: a frame written by a driver with
//! a different [`AlertRecord`](crate::AlertRecord) or
//! [`ObservationRow`](fink_fat_sql::rows::ObservationRow) layout cannot be
//! read back. A header would not survive the logs' lifecycle (both are
//! truncated to zero bytes once their content is safe), so the format
//! version is carried by the **filename** instead (`….v2.rkyvlog`).
//!
//! A new version must not silently ignore a log written by an older one:
//! its entries (an acknowledged night, rows not yet in Postgres) exist
//! nowhere else. [`check_legacy_logs`] removes an older log only when it is
//! empty and refuses to start otherwise.

use camino::{Utf8Path, Utf8PathBuf};

use crate::error::{Result, StreamError};

/// What [`check_legacy_logs`] found at one legacy filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyLog {
    /// No file: nothing to do.
    Absent,
    /// An empty file: nothing to lose, safe to remove.
    Empty,
    /// A file with content written by an older driver.
    NonEmpty,
}

impl LegacyLog {
    /// Classify a legacy log from its length, `None` when it does not exist.
    pub fn from_len(len: Option<u64>) -> Self {
        match len {
            None => Self::Absent,
            Some(0) => Self::Empty,
            Some(_) => Self::NonEmpty,
        }
    }
}

/// Make sure no log of an older format lies next to `current`.
///
/// For each name of `legacy_names`, in `current`'s directory: an absent
/// file is fine, an empty one is removed, a non-empty one is an error.
///
/// # Arguments
/// * `current` – Path of the current-format log.
/// * `legacy_names` – Filenames the same log had in older formats.
///
/// # Errors
/// [`StreamError::LegacyLog`] for a non-empty legacy log, [`StreamError::Io`]
/// when a legacy log cannot be inspected or removed.
pub fn check_legacy_logs(current: &Utf8Path, legacy_names: &[&str]) -> Result<()> {
    let dir = current.parent().unwrap_or(Utf8Path::new("."));
    for name in legacy_names {
        let path = dir.join(name);
        let len = match std::fs::metadata(&path) {
            Ok(metadata) => Some(metadata.len()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        match LegacyLog::from_len(len) {
            LegacyLog::Absent => {}
            LegacyLog::Empty => {
                tracing::info!(%path, "removed an empty log of an older format");
                std::fs::remove_file(&path)?;
            }
            LegacyLog::NonEmpty => {
                return Err(StreamError::LegacyLog {
                    legacy: path,
                    current: Utf8PathBuf::from(current),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn a_legacy_log_is_classified_by_its_length() {
        assert_eq!(LegacyLog::from_len(None), LegacyLog::Absent);
        assert_eq!(LegacyLog::from_len(Some(0)), LegacyLog::Empty);
        assert_eq!(LegacyLog::from_len(Some(42)), LegacyLog::NonEmpty);
    }

    #[test]
    fn empty_legacy_logs_are_removed_and_non_empty_ones_refused() {
        let dir = TempDir::new().unwrap();
        let dir = Utf8Path::from_path(dir.path()).unwrap();
        let current = dir.join("log.v2.rkyvlog");

        assert!(
            check_legacy_logs(&current, &["log.rkyvlog"]).is_ok(),
            "absent"
        );

        std::fs::write(dir.join("log.rkyvlog"), b"").unwrap();
        assert!(check_legacy_logs(&current, &["log.rkyvlog"]).is_ok());
        assert!(
            !dir.join("log.rkyvlog").exists(),
            "empty legacy log removed"
        );

        std::fs::write(dir.join("log.rkyvlog"), b"frames").unwrap();
        assert!(matches!(
            check_legacy_logs(&current, &["log.rkyvlog"]),
            Err(StreamError::LegacyLog { .. })
        ));
        assert!(
            dir.join("log.rkyvlog").exists(),
            "never deleted with content"
        );
    }
}
