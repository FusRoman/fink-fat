//! Postgres sink of fink-fat: the table schema, the row shapes, and the
//! loaders that write a [`BranchCollection`] and its observations into the
//! database read by `fink-fat-explorer`.
//!
//! Shared by the `fink-fat convert --format sql` CLI (full reload, see
//! [`write_bulk_tables`]) and the streaming binary, which reuses the same
//! building blocks so the schema and the row encoding exist only once.
//!
//! # Tables
//!
//! The 8 loaded tables, joined by `branch_id` / `hypothesis_id` / `id`:
//! `observations`, the 6 trajectory tables (`branches`, `kf_bank`,
//! `branch_observations`, `hypotheses`, `kf_state`, `branch_best_state` — a
//! denormalized copy of each branch's best hypothesis state that the
//! explorer's homepage reads instead of probing `hypotheses`/`kf_state`
//! once per branch), and `archived_trajectories`. Every write of the
//! trajectory tables also writes, in its transaction ([`lineage_tables`]):
//! `lineage_status` and the completed `lineage_admin_commands`
//! ([`lifecycle`]), the reports of the nights it publishes
//! (`night_summary`, `night_lineage_updates`, [`nights`]) and the
//! per-lineage `lineage_overview` ([`overview`]). See [`schema`] for their
//! persistence (all WAL-logged, all created by the refinery migrations) and
//! the tables owned by the explorer and `submit`.
//!
//! # Two writers
//!
//! | | `fink-fat convert` | streaming pipeline |
//! |-|--------------------|--------------------|
//! | `observations` | full reload | idempotent inserts, live ([`incremental`]) |
//! | trajectory tables | full reload (`TRUNCATE` + `COPY`) | nightly delta, or full rewrite on request ([`night_sync`]) |
//! | `archived_trajectories` | full reload | idempotent inserts, before the nightly sync |
//! | `fink_fat_sync_state` | recorded with the reload | recorded with each sync ([`sync_state`]) |
//! | schema | [`schema::migrate`] | [`schema::migrate`] |
//! | entry point | [`write_bulk_tables`] | [`incremental`], [`night_sync`] |
//!
//! Both build their rows with the same pure functions ([`build`]) and write
//! them with the same `COPY` loaders ([`copy`]) and DDL scripts ([`schema`]).
//! Which of delta and full rewrite a nightly sync runs is decided from
//! `fink_fat_sync_state` ([`sync_state::plan_sync`]).
//!
//! # Modules
//!
//! | Module | Role |
//! |--------|------|
//! | [`rows`] | Plain row structs, no logic |
//! | [`build`] | Pure functions turning branches into those rows (unit-tested) |
//! | [`delta`] | Pure computation of a night's delta against the tables (unit-tested) |
//! | [`family`] | Dynamical-family classification stored in `dynamic_family` columns |
//! | [`schema`] | DDL, backed by the `.sql` files of the crate's `sql/` directory |
//! | [`mod@connect`] | [`connect()`]: opening a connection |
//! | [`copy`] | `COPY ... FROM STDIN BINARY` loaders, one per table |
//! | [`load`] | Bulk loads: [`write_bulk_tables`], [`load_trajectory_tables`] |
//! | [`incremental`] | Idempotent inserts into `observations` / `archived_trajectories` |
//! | [`lifecycle`] | `lineage_status` (classes, trash) and `lineage_admin_commands` |
//! | [`nights`] | `night_summary` and `night_lineage_updates`, from the engine's night reports |
//! | [`overview`] | `lineage_overview`, recomputed from `branches` and `lineage_status` |
//! | [`lineage_tables`] | [`lineage_tables::write_lineage_tables`]: the three above, in one call |
//! | [`night_sync`] | Nightly sync of the trajectory tables: delta, or full rewrite |
//! | [`sync_state`] | `fink_fat_sync_state`: record of each write, delta or full rewrite |
//! | [`queries`] | Read-side SQL text shared by `fink-fat submit` and the explorer |
//! | [`error`] | [`SqlError`] |
//!
//! # Conventions
//!
//! `u64`/`usize` fields are cast to `i64` throughout — Postgres has no
//! unsigned integer type. No TLS: [`connect()`] uses `NoTls`,
//! suitable for a local/trusted Postgres instance. Add TLS
//! support before talking to a non-local database.
//!
//! Bulk loads drop the secondary indexes / foreign keys of the tables they
//! fill before their `COPY`s and rebuild them after
//! ([`schema::drop_trajectory_constraints`] /
//! [`schema::restore_trajectory_constraints`]) — safe because the tables
//! are filled from scratch inside one transaction, invisible until commit.
//! The nightly sync writes the live tables with their constraints in place.
//!
//! [`BranchCollection`]: fink_fat_engine::topocentric_kf::branching::BranchCollection

#![warn(missing_docs)]

pub mod build;
pub mod connect;
pub mod copy;
pub mod delta;
pub mod error;
pub mod family;
pub mod incremental;
pub mod lifecycle;
pub mod lineage_tables;
pub mod load;
pub mod night_sync;
pub mod nights;
pub mod overview;
pub mod queries;
pub mod rows;
pub mod schema;
pub mod sync_state;

pub use connect::connect;
pub use error::SqlError;
/// The `observations.survey` type, re-exported so writers need not depend
/// on `fink-fat-ades` themselves.
pub use fink_fat_ades::survey::Survey;
pub use load::{load_trajectory_tables, write_bulk_tables};
