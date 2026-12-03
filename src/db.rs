//! `fink-fat db`: inspect and migrate the schema of the Postgres database.
//!
//! * `db status` compares the migrations applied to the database with those
//!   compiled into this binary, and changes nothing
//!   ([`schema::schema_status`]);
//! * `db migrate` applies the pending ones explicitly ([`schema::migrate`]) —
//!   what `stream`, `convert` and `submit` otherwise do when they start;
//! * `db resync` makes the stream's next nightly sync rewrite every row of
//!   the trajectory tables instead of applying a delta
//!   ([`sync_state::request_full_resync`]). The stream holds the engine's
//!   state, so it does the rewrite itself, at its next night close or
//!   start-up; this command only asks for it;
//! * `db adopt-run` lets the stream take the database over from another
//!   tracking run, which it otherwise refuses
//!   ([`sync_state::request_reset`]): same principle, the stream's next sync
//!   resets the engine tables to its run.

use fink_fat_sql::{
    schema::{self, SchemaStatus},
    sync_state,
};
use fink_fat_stream::DatabaseConfig;
use serde_json::{Value, json};

use crate::init_cli::DbCommand;

/// Run `fink-fat db` (see the [module doc](self)).
///
/// # Errors
/// No database URL is given, the database is unreachable, or a migration
/// fails or conflicts with the database.
pub fn db(command: DbCommand) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        DbCommand::Status { database_url, json } => {
            let status = schema::schema_status(&mut connect(database_url)?)?;
            if json {
                println!("{}", status_json(&status));
            } else {
                print!("{}", status_text(&status));
            }
        }
        DbCommand::Migrate { database_url } => {
            let report = schema::migrate(&mut connect(database_url)?)?;
            for migration in report.applied_migrations() {
                println!("applied: {migration}");
            }
            if report.applied_migrations().is_empty() {
                println!("up to date, nothing to apply");
            }
        }
        DbCommand::Resync { database_url } => {
            sync_state::request_full_resync(&mut connect(database_url)?)?;
            println!("{RESYNC_REQUESTED}");
        }
        DbCommand::AdoptRun { database_url } => {
            sync_state::request_reset(&mut connect(database_url)?)?;
            println!("{RESET_REQUESTED}");
        }
    }
    Ok(())
}

/// Connect with the URL given, else the one of the environment, exactly as
/// the stream resolves it ([`DatabaseConfig`]).
///
/// # Errors
/// Neither is set, or the server cannot be reached.
fn connect(database_url: Option<String>) -> Result<postgres::Client, Box<dyn std::error::Error>> {
    let config = DatabaseConfig {
        url: database_url,
        ..DatabaseConfig::default()
    };
    let url = config.resolve_url()?;
    Ok(fink_fat_sql::connect(&url, Some(config.connect_timeout()))?)
}

/// What `db resync` tells the user once the request is recorded.
const RESYNC_REQUESTED: &str = "full resync requested: the stream's next sync \
     (night close or start-up) rewrites every row of the trajectory tables";

/// What `db adopt-run` tells the user once the request is recorded.
const RESET_REQUESTED: &str = "reset requested: if the stream's next sync (night close or \
     start-up) comes from another tracking run, or from an older snapshot, it resets the engine \
     tables to that run and unlinks the explorer's history from the previous one; otherwise it \
     syncs as usual and the request is dropped";

/// Display every item of a list.
fn texts<T: ToString>(items: &[T]) -> Vec<String> {
    items.iter().map(T::to_string).collect()
}

/// Render a status for scripts (pure): `version` (`null` when nothing is
/// applied), and the `applied`, `pending` and `conflicts` lists of texts.
fn status_json(status: &SchemaStatus) -> Value {
    json!({
        "version": status.version(),
        "applied": texts(&status.applied),
        "pending": texts(&status.pending),
        "conflicts": texts(&status.conflicts),
    })
}

/// Render a status for a terminal (pure).
fn status_text(status: &SchemaStatus) -> String {
    let version = status
        .version()
        .map_or_else(|| "none".to_owned(), |version| format!("V{version}"));
    let mut text = format!("schema version: {version}\n");
    for (label, items) in [
        ("applied", texts(&status.applied)),
        ("pending", texts(&status.pending)),
        ("conflict", texts(&status.conflicts)),
    ] {
        for item in items {
            text.push_str(&format!("{label}: {item}\n"));
        }
    }
    if status.pending.is_empty() && status.conflicts.is_empty() {
        text.push_str("up to date\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use fink_fat_sql::schema::{MigrationConflict, MigrationId};

    use super::*;

    fn id(version: i32, name: &str) -> MigrationId {
        MigrationId {
            version,
            name: name.to_owned(),
        }
    }

    #[test]
    fn json_lists_every_migration_under_stable_keys() {
        let status = SchemaStatus {
            applied: vec![id(1, "baseline")],
            pending: vec![id(2, "noop")],
            conflicts: vec![MigrationConflict::Unknown(id(3, "future"))],
        };
        assert_eq!(
            status_json(&status),
            json!({
                "version": 1,
                "applied": ["V1__baseline"],
                "pending": ["V2__noop"],
                "conflicts": ["V3__future is applied but unknown to this binary"],
            })
        );
    }

    #[test]
    fn an_empty_database_has_no_version() {
        let status = SchemaStatus::default();
        assert_eq!(status_json(&status)["version"], Value::Null);
        assert_eq!(status_text(&status), "schema version: none\nup to date\n");
    }

    #[test]
    fn text_is_up_to_date_only_without_pending_nor_conflict() {
        let mut status = SchemaStatus {
            applied: vec![id(1, "baseline")],
            ..SchemaStatus::default()
        };
        assert!(status_text(&status).ends_with("up to date\n"));
        status.pending.push(id(2, "noop"));
        assert_eq!(
            status_text(&status),
            "schema version: V1\napplied: V1__baseline\npending: V2__noop\n"
        );
    }
}
