//! Admin commands as the explorer sends them: validating a request before
//! it reaches the database, and reading back what became of each lineage.
//! Pure, shared by the server function and the confirmation modal.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub use fink_fat_types::AdminAction;

/// Longest note kept with a command, in characters (the `CHECK` of
/// `lineage_admin_commands.note`, migration V6).
pub const MAX_NOTE_CHARS: usize = 500;

/// Most lineages one request may act on.
pub const MAX_COMMANDS_PER_REQUEST: usize = 500;

/// Why a request was refused before reaching the database.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RequestError {
    /// No lineage selected.
    #[error("no lineage selected")]
    Empty,
    /// More lineages than [`MAX_COMMANDS_PER_REQUEST`].
    #[error("{0} lineages selected, at most {MAX_COMMANDS_PER_REQUEST} per request")]
    TooMany(usize),
    /// A note longer than [`MAX_NOTE_CHARS`].
    #[error("the note has {0} characters, at most {MAX_NOTE_CHARS} are kept")]
    NoteTooLong(usize),
    /// The same lineage asked for two different actions.
    #[error("lineage {0} is asked to be both archived and reactivated")]
    ConflictingActions(String),
}

/// A request ready for the database: distinct designations in their first
/// order, the action of each one, and the note.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedRequest {
    /// Distinct, trimmed, non-empty designations.
    pub designations: Vec<String>,
    /// `actions[i]` applies to `designations[i]`.
    pub actions: Vec<AdminAction>,
    /// The trimmed note, `None` when blank.
    pub note: Option<String>,
}

/// Checks a request and puts it in the shape the queuing query binds.
///
/// Blank designations are dropped and repeated ones merged (the first one
/// keeps its place); a lineage asked for two different actions is refused.
///
/// # Arguments
/// * `commands` — the lineages and what to do with each one.
/// * `note` — the admin's note, trimmed; blank means none.
///
/// # Errors
/// See [`RequestError`].
pub fn validate_request(
    commands: &[(String, AdminAction)],
    note: Option<&str>,
) -> Result<ValidatedRequest, RequestError> {
    let note = note.map(str::trim).filter(|note| !note.is_empty());
    if let Some(note) = note {
        let n_chars = note.chars().count();
        if n_chars > MAX_NOTE_CHARS {
            return Err(RequestError::NoteTooLong(n_chars));
        }
    }

    let mut seen: HashMap<&str, AdminAction> = HashMap::new();
    let mut designations = Vec::new();
    let mut actions = Vec::new();
    for (designation, action) in commands {
        let designation = designation.trim();
        if designation.is_empty() {
            continue;
        }
        match seen.insert(designation, *action) {
            None => {
                designations.push(designation.to_string());
                actions.push(*action);
            }
            Some(previous) if previous == *action => {}
            Some(_) => return Err(RequestError::ConflictingActions(designation.to_string())),
        }
    }

    if designations.is_empty() {
        return Err(RequestError::Empty);
    }
    if designations.len() > MAX_COMMANDS_PER_REQUEST {
        return Err(RequestError::TooMany(designations.len()));
    }
    Ok(ValidatedRequest {
        designations,
        actions,
        note: note.map(str::to_string),
    })
}

/// What became of one lineage of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnqueueOutcome {
    /// Queued as this command id; applied when the next night opens.
    Queued(i64),
    /// In the trash, but a command on it is already pending.
    AlreadyPending,
    /// Not in the trash (tracked, archived, or unknown): nothing queued.
    NotInTrash,
}

impl EnqueueOutcome {
    /// Reads one row of the queuing query
    /// (`fink_fat_sql::queries::lifecycle::ENQUEUE_COMMANDS_QUERY`).
    ///
    /// # Arguments
    /// * `command_id` — the id of the command inserted, `None` when none.
    /// * `in_trash` — whether the lineage is in the trash.
    pub fn from_row(command_id: Option<i64>, in_trash: bool) -> Self {
        match command_id {
            Some(id) => Self::Queued(id),
            None if in_trash => Self::AlreadyPending,
            None => Self::NotInTrash,
        }
    }
}

/// What became of every lineage of a request, in request order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnqueueReport {
    /// Each designation with its outcome.
    pub outcomes: Vec<(String, EnqueueOutcome)>,
}

impl EnqueueReport {
    /// Puts the rows of the queuing query (in any order) back in request
    /// order.
    ///
    /// # Arguments
    /// * `designations` — the request's designations
    ///   ([`ValidatedRequest::designations`]).
    /// * `rows` — `(lineage_designation, command_id, in_trash)` per row.
    ///
    /// # Return
    /// One outcome per designation; a designation without a row (which
    /// the query never leaves out) counts as [`EnqueueOutcome::NotInTrash`].
    pub fn in_request_order(
        designations: &[String],
        rows: impl IntoIterator<Item = (String, Option<i64>, bool)>,
    ) -> Self {
        let mut by_designation: HashMap<String, EnqueueOutcome> = rows
            .into_iter()
            .map(|(designation, command_id, in_trash)| {
                (designation, EnqueueOutcome::from_row(command_id, in_trash))
            })
            .collect();
        let outcomes = designations
            .iter()
            .map(|designation| {
                let outcome = by_designation
                    .remove(designation)
                    .unwrap_or(EnqueueOutcome::NotInTrash);
                (designation.clone(), outcome)
            })
            .collect();
        Self { outcomes }
    }

    /// How many lineages got each outcome: queued, already pending, not in
    /// the trash.
    pub fn counts(&self) -> (usize, usize, usize) {
        self.outcomes.iter().fold(
            (0, 0, 0),
            |(queued, pending, absent), (_, outcome)| match outcome {
                EnqueueOutcome::Queued(_) => (queued + 1, pending, absent),
                EnqueueOutcome::AlreadyPending => (queued, pending + 1, absent),
                EnqueueOutcome::NotInTrash => (queued, pending, absent + 1),
            },
        )
    }

    /// The designations that got `outcome`'s kind (any command id for
    /// [`EnqueueOutcome::Queued`]).
    pub fn designations_with(&self, kind: EnqueueOutcome) -> Vec<&str> {
        self.outcomes
            .iter()
            .filter(|(_, outcome)| std::mem::discriminant(outcome) == std::mem::discriminant(&kind))
            .map(|(designation, _)| designation.as_str())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commands(items: &[(&str, AdminAction)]) -> Vec<(String, AdminAction)> {
        items
            .iter()
            .map(|(designation, action)| (designation.to_string(), *action))
            .collect()
    }

    #[test]
    fn a_request_is_trimmed_and_deduplicated_in_order() {
        let request = validate_request(
            &commands(&[
                (" B ", AdminAction::Reactivate),
                ("A", AdminAction::Delete),
                ("", AdminAction::Delete),
                ("B", AdminAction::Reactivate),
            ]),
            Some("  checked by hand \n"),
        )
        .unwrap();
        assert_eq!(request.designations, ["B", "A"]);
        assert_eq!(
            request.actions,
            [AdminAction::Reactivate, AdminAction::Delete]
        );
        assert_eq!(request.note.as_deref(), Some("checked by hand"));
    }

    #[test]
    fn a_blank_note_is_none() {
        let request = validate_request(&commands(&[("A", AdminAction::Delete)]), Some("   "));
        assert_eq!(request.unwrap().note, None);
    }

    #[test]
    fn invalid_requests_are_refused() {
        assert_eq!(validate_request(&[], None), Err(RequestError::Empty));
        assert_eq!(
            validate_request(&commands(&[(" ", AdminAction::Delete)]), None),
            Err(RequestError::Empty)
        );
        assert_eq!(
            validate_request(
                &commands(&[("A", AdminAction::Delete), ("A", AdminAction::Reactivate)]),
                None
            ),
            Err(RequestError::ConflictingActions("A".to_string()))
        );
        let too_many: Vec<(String, AdminAction)> = (0..=MAX_COMMANDS_PER_REQUEST)
            .map(|i| (format!("L{i}"), AdminAction::Delete))
            .collect();
        assert_eq!(
            validate_request(&too_many, None),
            Err(RequestError::TooMany(MAX_COMMANDS_PER_REQUEST + 1))
        );
    }

    #[test]
    fn the_note_limit_counts_characters() {
        let at_limit = "é".repeat(MAX_NOTE_CHARS);
        assert!(
            validate_request(&commands(&[("A", AdminAction::Delete)]), Some(&at_limit)).is_ok()
        );
        let over = "é".repeat(MAX_NOTE_CHARS + 1);
        assert_eq!(
            validate_request(&commands(&[("A", AdminAction::Delete)]), Some(&over)),
            Err(RequestError::NoteTooLong(MAX_NOTE_CHARS + 1))
        );
    }

    #[test]
    fn outcome_from_row() {
        assert_eq!(
            EnqueueOutcome::from_row(Some(7), true),
            EnqueueOutcome::Queued(7)
        );
        assert_eq!(
            EnqueueOutcome::from_row(None, true),
            EnqueueOutcome::AlreadyPending
        );
        assert_eq!(
            EnqueueOutcome::from_row(None, false),
            EnqueueOutcome::NotInTrash
        );
    }

    #[test]
    fn the_report_follows_the_request_order() {
        let designations = ["B".to_string(), "A".to_string(), "C".to_string()];
        let report = EnqueueReport::in_request_order(
            &designations,
            [
                ("A".to_string(), None, true),
                ("B".to_string(), Some(4), true),
            ],
        );
        assert_eq!(
            report.outcomes,
            [
                ("B".to_string(), EnqueueOutcome::Queued(4)),
                ("A".to_string(), EnqueueOutcome::AlreadyPending),
                ("C".to_string(), EnqueueOutcome::NotInTrash),
            ]
        );
    }

    #[test]
    fn report_counts_and_filters() {
        let report = EnqueueReport {
            outcomes: vec![
                ("A".to_string(), EnqueueOutcome::Queued(1)),
                ("B".to_string(), EnqueueOutcome::AlreadyPending),
                ("C".to_string(), EnqueueOutcome::Queued(2)),
                ("D".to_string(), EnqueueOutcome::NotInTrash),
            ],
        };
        assert_eq!(report.counts(), (2, 1, 1));
        assert_eq!(
            report.designations_with(EnqueueOutcome::Queued(0)),
            ["A", "C"]
        );
        assert_eq!(report.designations_with(EnqueueOutcome::NotInTrash), ["D"]);
    }
}
