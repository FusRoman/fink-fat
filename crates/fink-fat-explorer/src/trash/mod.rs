//! The lineage lifecycle in the explorer: the trash where the tracker puts
//! the protected lineages that went stale, the lifecycle of one lineage,
//! and the admin commands that reactivate or archive a trashed lineage.
//!
//! The explorer never changes the engine's state itself: an admin queues a
//! command in `lineage_admin_commands`, the streaming pipeline applies it
//! when it opens the next night, and that night's sync publishes the result
//! (`lineage_status`, the trajectory tables) and the command's outcome.
//!
//! | Module | Holds |
//! |--------|-------|
//! | [`requests`] | Pure validation of a request and reading of what became of it |
//! | [`data`] | The types and server functions (SQL of [`fink_fat_sql::queries::lifecycle`]) |
//! | [`status_filter`] | The active / trashed filter of the lineage table |
//! | [`badges`] | Labels and badges shared by every view |
//! | [`command_modal`] | The confirmation modal of an admin action |
//! | [`commands`] | The Commands tab (pending, history) |
//! | [`panel`] | The lifecycle on a lineage page |
//! | [`page`] | The `/trash` route |
//!
//! Every write is admin only (the server functions call
//! [`require_admin`](crate::access::require_admin)); the public instance
//! sees the state of the trash, never the commands.

pub mod badges;
pub mod command_modal;
pub mod commands;
pub mod data;
/// The SQL of this module against a dedicated Postgres database.
#[cfg(all(test, feature = "server"))]
mod db_tests;
pub mod page;
pub mod panel;
pub mod requests;
pub mod status_filter;
