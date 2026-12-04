//! The alert counts of a night, as the journal records them.
//!
//! Every alert the driver receives leaves exactly one
//! [`JournalEntry`] — [`JournalEntry::Alert`] when accepted,
//! [`JournalEntry::Rejected`] otherwise — so the counts since the last close
//! are a fold of the journal ([`NightCounters::apply`]). The live run applies
//! each entry as it queues it; a restart rebuilds the same counts from the
//! entries it reads back ([`NightCounters::of`]). They become the
//! [`AlertCounts`] of the night's report when it closes.
//!
//! [`journaled_alert_ids`] gives the `diaSourceId`s a restarted driver has
//! already counted, so that their redelivery is not counted twice.

use std::collections::HashSet;

use fink_fat_engine::topocentric_kf::branching::AlertCounts;

use crate::journal::{JournalEntry, RejectReason};

/// Alert counts since the last close (see the [module doc](self)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NightCounters {
    /// The counts so far.
    counts: AlertCounts,
}

impl NightCounters {
    /// The counts of `entries`, in any order. Pure.
    pub fn of<'a>(entries: impl IntoIterator<Item = &'a JournalEntry>) -> Self {
        let mut counters = Self::default();
        entries.into_iter().for_each(|entry| counters.apply(entry));
        counters
    }

    /// Count `entry`: one received alert per [`JournalEntry::Alert`] or
    /// [`JournalEntry::Rejected`], counted by fate; a visit marker counts
    /// nothing.
    pub fn apply(&mut self, entry: &JournalEntry) {
        let counts = &mut self.counts;
        let fate = match entry {
            JournalEntry::Alert(_) => &mut counts.n_accepted,
            JournalEntry::Rejected { reason, .. } => match reason {
                RejectReason::NoDiaObject => &mut counts.n_rejected_no_object,
                RejectReason::Cut => &mut counts.n_rejected_cut,
                RejectReason::Unconvertible => &mut counts.n_rejected_unconvertible,
                RejectReason::Duplicate => &mut counts.n_rejected_duplicate,
                RejectReason::Late => &mut counts.n_late,
            },
            JournalEntry::VisitEmitted { .. } => return,
        };
        *fate += 1;
        counts.n_received += 1;
    }

    /// The counts so far.
    pub fn counts(&self) -> AlertCounts {
        self.counts
    }
}

/// The `diaSourceId`s of the received alerts `entries` record (see
/// [`JournalEntry::dia_source_id`]). Pure.
pub fn journaled_alert_ids<'a>(
    entries: impl IntoIterator<Item = &'a JournalEntry>,
) -> HashSet<i64> {
    entries
        .into_iter()
        .filter_map(JournalEntry::dia_source_id)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::tests::sample_record;

    fn rejected(dia_source_id: i64, reason: RejectReason) -> JournalEntry {
        JournalEntry::Rejected {
            dia_source_id,
            reason,
        }
    }

    fn entries() -> Vec<JournalEntry> {
        vec![
            rejected(1, RejectReason::Cut),
            JournalEntry::Alert(sample_record()),
            JournalEntry::VisitEmitted { visit: 7 },
            rejected(2, RejectReason::Duplicate),
            rejected(3, RejectReason::Late),
            rejected(4, RejectReason::NoDiaObject),
            rejected(5, RejectReason::Unconvertible),
            rejected(6, RejectReason::Cut),
        ]
    }

    #[test]
    fn each_received_alert_is_counted_once_by_fate() {
        assert_eq!(
            NightCounters::of(&entries()).counts(),
            AlertCounts {
                n_received: 7,
                n_accepted: 1,
                n_rejected_no_object: 1,
                n_rejected_cut: 2,
                n_rejected_unconvertible: 1,
                n_rejected_duplicate: 1,
                n_late: 1,
            }
        );
    }

    #[test]
    fn counting_live_and_folding_the_journal_agree() {
        let mut live = NightCounters::default();
        for entry in &entries() {
            live.apply(entry);
        }
        assert_eq!(live, NightCounters::of(&entries()));
    }

    #[test]
    fn the_received_count_is_the_sum_of_the_fates() {
        let counts = NightCounters::of(&entries()).counts();
        assert_eq!(
            counts.n_received,
            counts.n_accepted
                + counts.n_rejected_no_object
                + counts.n_rejected_cut
                + counts.n_rejected_unconvertible
                + counts.n_rejected_duplicate
                + counts.n_late
        );
    }

    #[test]
    fn journaled_ids_skip_the_visit_markers() {
        assert_eq!(
            journaled_alert_ids(&entries()),
            HashSet::from([1, 2, 3, 4, 5, 6, sample_record().dia_source_id])
        );
    }
}
