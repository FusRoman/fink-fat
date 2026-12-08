//! The archive of closed trajectories (`archived_trajectories.rkyvlog`).
//!
//! A [`framed_file`] log with one
//! `Vec<ArchivedTrajectory>` frame per night that archived something. One
//! frame per *night* rather than per trajectory: rkyv archives carry a small
//! fixed overhead each, and a night's batch is typically a handful of
//! trajectories.
//!
//! The tracking loops (`fink-fat track`, `fink-fat-stream`) only append
//! ([`Appender`]); offline consumers (`fink-fat convert`,
//! `tracking_analysis`) read the whole run back ([`read_log`]).

use camino::Utf8Path;
use fink_fat_engine::topocentric_kf::branching::ArchivedTrajectory;

use crate::{error::Result, framed_file};

/// Read every trajectory archived in the log at `path`, in the order they
/// were appended.
///
/// A missing file is "no trajectory archived yet" (`Ok(vec![])`). A
/// truncated last batch (the process was killed while appending it) is
/// ignored.
///
/// # Errors
/// See [`framed_file::read_all`].
pub fn read_log(path: &Utf8Path) -> Result<Vec<ArchivedTrajectory>> {
    Ok(framed_file::read_all::<Vec<ArchivedTrajectory>>(path)?
        .frames
        .into_iter()
        .flatten()
        .collect())
}

/// Writer appending each night's archived trajectories to the archive log.
///
/// Kept open for a whole run. An archived batch is on disk as soon as the
/// caller [`flushes`](Self::flush) or [`syncs`](Self::sync) it,
/// independently of the (much less frequent) snapshot cadence.
#[derive(Debug)]
pub struct Appender(framed_file::Appender<Vec<ArchivedTrajectory>>);

impl Appender {
    /// Open (or create) the archive log at `path`, cutting a torn last batch
    /// (see [`framed_file::Appender::open_unread`]).
    ///
    /// # Errors
    /// See [`framed_file::Appender::open_unread`].
    pub fn open(path: &Utf8Path) -> Result<Self> {
        framed_file::Appender::open_unread(path).map(Self)
    }

    /// Append one night's `batch` as a single frame (buffered). A no-op when
    /// `batch` is empty, so a quiet night never grows the file.
    ///
    /// # Errors
    /// See [`framed_file::Appender::append`].
    pub fn append(&mut self, batch: &[ArchivedTrajectory]) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        self.0.append(&batch.to_vec())
    }

    /// See [`framed_file::Appender::flush`].
    ///
    /// # Errors
    /// See [`framed_file::Appender::flush`].
    pub fn flush(&mut self) -> Result<()> {
        self.0.flush()
    }

    /// See [`framed_file::Appender::sync`].
    ///
    /// # Errors
    /// See [`framed_file::Appender::sync`].
    pub fn sync(&mut self) -> Result<()> {
        self.0.sync()
    }
}

#[cfg(test)]
mod tests {
    use camino::Utf8PathBuf;
    use fink_fat_engine::topocentric_kf::{branching::BranchId, single_kalman::KFStateSnapshot};
    use tempfile::TempDir;

    use super::*;
    use crate::IoError;

    fn archive_path(dir: &TempDir) -> Utf8PathBuf {
        Utf8PathBuf::from_path_buf(dir.path().join("archived_trajectories.rkyvlog")).unwrap()
    }

    /// A trajectory whose every field is derived from `id`.
    fn trajectory(id: u64) -> ArchivedTrajectory {
        let x = id as f64;
        ArchivedTrajectory {
            designation: BranchId(format!("L{id}-B0")),
            lineage_id: id,
            track_ids: vec![10 * id, 10 * id + 1, 10 * id + 2],
            cumulative_llr: 1.5 * x,
            n_real_updates: 3,
            last_real_update_step: id as usize,
            archived_at_step: id as usize + 10,
            map_state: KFStateSnapshot {
                state: [x, 0.1, 0.2, 0.3, 1e-3, 2.0],
                covariance: [x; 36],
                epoch: 60_000.0 + x,
                r_obs: [1.0, 0.0, 0.0],
                v_obs: [0.0, 0.017, 0.0],
                universal_anomaly: Some(0.5),
                kalman_gain: None,
                nis_ema: Some(1.0),
            },
            absolute_magnitude_estimate: Some(15.0 + x),
            absolute_magnitude_sample_count: 3,
        }
    }

    /// Every field of `actual` matches `expected`, in order.
    fn assert_same(actual: &[ArchivedTrajectory], expected: &[ArchivedTrajectory]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.designation, e.designation);
            assert_eq!(a.lineage_id, e.lineage_id);
            assert_eq!(a.track_ids, e.track_ids);
            assert_eq!(a.cumulative_llr, e.cumulative_llr);
            assert_eq!(a.n_real_updates, e.n_real_updates);
            assert_eq!(a.last_real_update_step, e.last_real_update_step);
            assert_eq!(a.archived_at_step, e.archived_at_step);
            assert_eq!(a.map_state.state, e.map_state.state);
            assert_eq!(a.map_state.covariance, e.map_state.covariance);
            assert_eq!(a.map_state.epoch, e.map_state.epoch);
            assert_eq!(a.map_state.universal_anomaly, e.map_state.universal_anomaly);
            assert_eq!(a.map_state.kalman_gain, e.map_state.kalman_gain);
            assert_eq!(a.map_state.nis_ema, e.map_state.nis_ema);
            assert_eq!(a.absolute_magnitude_estimate, e.absolute_magnitude_estimate);
            assert_eq!(
                a.absolute_magnitude_sample_count,
                e.absolute_magnitude_sample_count
            );
        }
    }

    #[test]
    fn a_missing_archive_is_empty_and_quiet_nights_do_not_grow_it() {
        let dir = TempDir::new().unwrap();
        let path = archive_path(&dir);
        assert!(read_log(&path).unwrap().is_empty());

        let mut archive = Appender::open(&path).unwrap();
        archive.append(&[]).unwrap();
        archive.sync().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        assert!(read_log(&path).unwrap().is_empty());
    }

    #[test]
    fn nightly_batches_are_read_back_flattened_in_order_across_runs() {
        let dir = TempDir::new().unwrap();
        let path = archive_path(&dir);

        let mut archive = Appender::open(&path).unwrap();
        archive.append(&[trajectory(1), trajectory(2)]).unwrap();
        archive.append(&[]).unwrap();
        archive.append(&[trajectory(3)]).unwrap();
        archive.flush().unwrap();
        drop(archive);

        // A later run reopens the log and keeps appending after it.
        let mut archive = Appender::open(&path).unwrap();
        archive.append(&[trajectory(4)]).unwrap();
        archive.sync().unwrap();

        assert_same(
            &read_log(&path).unwrap(),
            &[trajectory(1), trajectory(2), trajectory(3), trajectory(4)],
        );
    }

    #[test]
    fn a_batch_torn_by_a_crash_does_not_swallow_the_next_runs() {
        let dir = TempDir::new().unwrap();
        let path = archive_path(&dir);
        let mut archive = Appender::open(&path).unwrap();
        archive.append(&[trajectory(1)]).unwrap();
        archive.flush().unwrap();
        drop(archive);

        // The process dies while writing the next batch: a length prefix
        // announcing more bytes than the file holds.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend(4_096u64.to_le_bytes());
        bytes.extend([0xAB; 100]);
        std::fs::write(&path, &bytes).unwrap();
        assert_same(&read_log(&path).unwrap(), &[trajectory(1)]);

        let mut archive = Appender::open(&path).unwrap();
        archive.append(&[trajectory(2)]).unwrap();
        archive.append(&[trajectory(3)]).unwrap();
        archive.flush().unwrap();

        assert_same(
            &read_log(&path).unwrap(),
            &[trajectory(1), trajectory(2), trajectory(3)],
        );
    }

    #[test]
    fn a_corrupt_batch_is_an_error_naming_the_archive() {
        let dir = TempDir::new().unwrap();
        let path = archive_path(&dir);
        let mut bytes = 8u64.to_le_bytes().to_vec();
        bytes.extend([0xFF; 8]);
        std::fs::write(&path, bytes).unwrap();

        let err = read_log(&path).unwrap_err();
        assert!(matches!(err, IoError::Frame { .. }));
        assert!(err.to_string().contains(path.as_str()), "{err}");
    }
}
