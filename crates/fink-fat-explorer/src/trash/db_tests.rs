//! The SQL of the trash view and of the admin commands
//! ([`fink_fat_sql::queries::lifecycle`]) against a real Postgres with the
//! whole schema: queuing (one pending command per lineage, even under
//! concurrency), the keyset pagination of the trash, and the lifecycle of
//! one lineage.
//!
//! # Database
//!
//! A dedicated database, [`TEST_DATABASE`] (see [`crate::test_database`]),
//! with a single test: the steps follow each other on one queue.

use fink_fat_sql::queries::lifecycle::{
    ENQUEUE_COMMANDS_QUERY, LINEAGE_LIFECYCLE_QUERY, PENDING_COMMANDS_QUERY,
    TRASHED_LINEAGES_QUERY, TRASH_COUNT_QUERY,
};
use sqlx::PgPool;

use super::data::{CommandRow, LineageLifecycle, StaleReason, TrashedLineage, TrashedLineageRow};
use super::requests::{validate_request, AdminAction, EnqueueOutcome, EnqueueReport};

/// Database recreated for this test.
const TEST_DATABASE: &str = "fink_fat_explorer_trash_test";

/// `lineage_status` rows: designation, status, trashed night, reason.
const LINEAGES: &[(&str, &str, Option<i64>, Option<&str>)] = &[
    ("A1", "active", None, None),
    ("T1", "trashed", Some(61_000), Some("stale_low_llr")),
    ("T2", "trashed", Some(61_002), Some("stale_hard_age")),
    ("T3", "trashed", Some(61_002), Some("stale_low_llr")),
    ("T4", "trashed", None, Some("stale_low_llr")),
    ("T5", "trashed", Some(60_999), Some("stale_low_llr")),
];

/// Queues `commands` as the admin server function does.
async fn enqueue(pool: &PgPool, commands: &[(&str, AdminAction)], note: &str) -> EnqueueReport {
    let commands: Vec<(String, AdminAction)> = commands
        .iter()
        .map(|(designation, action)| (designation.to_string(), *action))
        .collect();
    let request = validate_request(&commands, Some(note)).expect("valid request");
    let actions: Vec<&str> = request.actions.iter().map(|a| a.as_str()).collect();
    let rows: Vec<(String, Option<i64>, bool)> = sqlx::query_as(ENQUEUE_COMMANDS_QUERY)
        .bind(&request.designations)
        .bind(&actions)
        .bind(&request.note)
        .fetch_all(pool)
        .await
        .expect("queue the commands");
    EnqueueReport::in_request_order(&request.designations, rows)
}

/// The outcomes of a report, without the designations.
fn outcomes(report: &EnqueueReport) -> Vec<EnqueueOutcome> {
    report
        .outcomes
        .iter()
        .map(|(_, outcome)| *outcome)
        .collect()
}

/// Every page of the trash, `limit` lineages at a time, as designations.
async fn walk_trash(pool: &PgPool, limit: i64) -> Vec<Vec<String>> {
    let mut pages = Vec::new();
    let mut cursor: Option<(Option<i64>, String)> = None;
    loop {
        let (night, designation) = cursor.clone().unwrap_or((None, String::new()));
        let rows: Vec<TrashedLineageRow> = sqlx::query_as(TRASHED_LINEAGES_QUERY)
            .bind(cursor.is_some())
            .bind(night)
            .bind(designation)
            .bind(limit + 1)
            .fetch_all(pool)
            .await
            .expect("read a page of the trash");
        let rows: Vec<TrashedLineage> = rows.into_iter().map(TrashedLineage::from).collect();
        let (page, next) = crate::keyset::split_page(rows, limit as usize, |row| {
            (row.trashed_at_night, row.lineage_designation.clone())
        });
        pages.push(
            page.into_iter()
                .map(|row| row.lineage_designation)
                .collect(),
        );
        match next {
            Some(next) => cursor = Some(next),
            None => return pages,
        }
    }
}

/// The lifecycle of one lineage, as the public server function reads it.
async fn lifecycle(pool: &PgPool, designation: &str) -> LineageLifecycle {
    #[allow(clippy::type_complexity, reason = "one tuple per row")]
    let row: (
        Option<String>,
        Option<String>,
        Option<i64>,
        Option<String>,
        Option<bool>,
        Option<i64>,
        Option<i64>,
        Option<i64>,
    ) = sqlx::query_as(LINEAGE_LIFECYCLE_QUERY)
        .bind(designation)
        .fetch_one(pool)
        .await
        .expect("read the lifecycle");
    LineageLifecycle::from_columns(
        row.0.as_deref(),
        row.1.as_deref(),
        row.2,
        row.3.as_deref(),
        row.4,
        row.5,
        row.6.map(|id| (id, row.7)),
    )
}

/// Records a command's outcome, as the streaming pipeline's sync does.
async fn record_outcome(pool: &PgPool, id: i64, outcome: &str, night: i64) {
    sqlx::query(
        "UPDATE lineage_admin_commands \
         SET outcome = $2, applied_at_night = $3, recorded_at = now() \
         WHERE id = $1 AND outcome IS NULL",
    )
    .bind(id)
    .bind(outcome)
    .bind(night)
    .execute(pool)
    .await
    .expect("record the outcome");
}

#[test]
fn commands_are_queued_once_per_lineage_and_the_trash_pages_through() {
    let url = crate::test_database::recreate(TEST_DATABASE);
    tokio::runtime::Runtime::new()
        .expect("runtime")
        .block_on(async {
            let pool = PgPool::connect(&url).await.expect("pool");
            for (i, (designation, status, night, reason)) in LINEAGES.iter().enumerate() {
                sqlx::query(
                    "INSERT INTO lineage_status \
                     (lineage_designation, lineage_id, status, class, trashed_at_night, trash_reason) \
                     VALUES ($1, $2, $3, 'protected', $4, $5)",
                )
                .bind(designation)
                .bind(i as i64)
                .bind(status)
                .bind(night)
                .bind(reason)
                .execute(&pool)
                .await
                .expect("insert a lineage_status row");
            }

            // The trash, most recently trashed first, unnamed nights last;
            // every lineage on exactly one page.
            let n_trashed: i64 = sqlx::query_scalar(TRASH_COUNT_QUERY)
                .fetch_one(&pool)
                .await
                .expect("count the trash");
            assert_eq!(n_trashed, 5);
            assert_eq!(
                walk_trash(&pool, 2).await,
                [vec!["T2", "T3"], vec!["T1", "T5"], vec!["T4"]]
            );
            assert_eq!(walk_trash(&pool, 10).await, [vec!["T2", "T3", "T1", "T5", "T4"]]);

            // Queued only for a lineage in the trash.
            let report = enqueue(
                &pool,
                &[
                    ("T1", AdminAction::Reactivate),
                    ("A1", AdminAction::Reactivate),
                    ("unknown", AdminAction::Delete),
                ],
                "checked by hand",
            )
            .await;
            let EnqueueOutcome::Queued(t1_command) = report.outcomes[0].1 else {
                panic!("T1 is in the trash: {report:?}");
            };
            assert_eq!(
                outcomes(&report)[1..],
                [EnqueueOutcome::NotInTrash, EnqueueOutcome::NotInTrash]
            );

            // A second command on a lineage with a pending one is skipped.
            let report = enqueue(&pool, &[("T1", AdminAction::Delete)], "").await;
            assert_eq!(outcomes(&report), [EnqueueOutcome::AlreadyPending]);

            // Two admins at once on the same lineage: one command only.
            let (first, second) = tokio::join!(
                enqueue(&pool, &[("T2", AdminAction::Delete)], ""),
                enqueue(&pool, &[("T2", AdminAction::Reactivate)], ""),
            );
            let mut both = [outcomes(&first)[0], outcomes(&second)[0]];
            both.sort_by_key(|outcome| matches!(outcome, EnqueueOutcome::Queued(_)));
            assert_eq!(both[0], EnqueueOutcome::AlreadyPending);
            assert!(matches!(both[1], EnqueueOutcome::Queued(_)));

            // The pending commands, oldest first, with the note.
            let pending: Vec<CommandRow> = sqlx::query_as(PENDING_COMMANDS_QUERY)
                .bind(100_i64)
                .fetch_all(&pool)
                .await
                .expect("read the pending commands");
            let pending: Vec<_> = pending.into_iter().filter_map(CommandRow::into_view).collect();
            assert_eq!(pending.len(), 2);
            assert!(pending.iter().all(|command| command.is_pending()));
            assert_eq!(pending[0].id, t1_command);
            assert_eq!(pending[0].action, AdminAction::Reactivate);
            assert_eq!(pending[0].note.as_deref(), Some("checked by hand"));
            assert_eq!(pending[1].lineage_designation, "T2");
            assert_eq!(pending[1].note, None, "a blank note is stored as NULL");

            // Once the pipeline recorded the outcome, the lineage takes a
            // new command.
            record_outcome(&pool, t1_command, "not_in_trash", 61_003).await;
            let report = enqueue(&pool, &[("T1", AdminAction::Delete)], "").await;
            let EnqueueOutcome::Queued(t1_delete) = report.outcomes[0].1 else {
                panic!("the T1 command is no longer pending: {report:?}");
            };

            // Lifecycle: in the trash, then archived once the sync removed
            // its row and recorded the delete.
            assert_eq!(
                lifecycle(&pool, "T1").await,
                LineageLifecycle::Trashed {
                    class: fink_fat_types::LineageClass::Protected,
                    since_night: Some(61_000),
                    reason: Some(StaleReason::LowLlr),
                    reactivation: None,
                }
            );
            record_outcome(&pool, t1_delete, "deleted", 61_004).await;
            sqlx::query("DELETE FROM lineage_status WHERE lineage_designation = 'T1'")
                .execute(&pool)
                .await
                .expect("the sync drops the archived lineage");
            assert_eq!(
                lifecycle(&pool, "T1").await,
                LineageLifecycle::Archived {
                    command_id: t1_delete,
                    night: Some(61_004),
                }
            );
            assert_eq!(lifecycle(&pool, "unknown").await, LineageLifecycle::Unknown);

            // The note's length limit holds in the database too.
            let too_long = "x".repeat(super::requests::MAX_NOTE_CHARS + 1);
            let refused = sqlx::query(
                "INSERT INTO lineage_admin_commands (lineage_designation, action, note) \
                 VALUES ('T3', 'delete', $1)",
            )
            .bind(too_long)
            .execute(&pool)
            .await;
            assert!(refused.is_err(), "a note over the limit is refused");
        });
}
