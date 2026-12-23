//! Identity of a tracking run: the namespace of its branch and lineage ids.
//!
//! [`IdCounters`](super::IdCounters) never hand out an id twice **within a
//! run**: a run is one uninterrupted line of snapshots, from the empty
//! collection it started with. Two runs (a storage wiped and started again,
//! another machine) both start their counters at `0`, so the same
//! `branch_id` names unrelated branches in each. A [`RunId`] tells them
//! apart: drawn once when a run starts, persisted in its snapshot, and
//! carried unchanged from night to night.
//!
//! Drawing it needs a source of randomness, which this pure crate does not
//! touch: `fink_fat_io::snapshot::load_or_start` draws it and persists it
//! at once. A collection built by hand ([`BranchCollection::empty`]) has
//! none.
//!
//! [`BranchCollection::empty`]: super::BranchCollection::empty

use std::fmt;

/// A run's identity: 128 random bits (a UUID v4 in practice), shown in the
/// usual 8-4-4-4-12 hexadecimal form.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct RunId(pub u128);

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hex = format!("{:032x}", self.0);
        write!(
            f,
            "{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_id_is_shown_as_a_uuid() {
        let run_id = RunId(0x0123_4567_89ab_cdef_0011_2233_4455_6677);
        assert_eq!(run_id.to_string(), "01234567-89ab-cdef-0011-223344556677");
        assert_eq!(RunId(1).to_string(), "00000000-0000-0000-0000-000000000001");
    }
}
