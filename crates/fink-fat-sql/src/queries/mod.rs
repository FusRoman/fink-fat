//! Read-side SQL text shared by every reader of the tables this crate
//! defines: the `fink-fat submit` CLI (synchronous `postgres`) and the
//! explorer (async `sqlx`). One exception writes: the explorer's admin
//! instance queues commands on trashed lineages
//! ([`lifecycle::ENQUEUE_COMMANDS_QUERY`]), the one write the database
//! accepts from outside the pipeline on the tables it mirrors.
//!
//! Only `&str` constants live here, no execution: each reader binds and runs
//! them with its own client. Keeping the text next to the migrations that
//! define the columns it reads means a schema change and the queries it
//! affects change together, and two readers can never read the same input
//! differently.
//!
//! | Module | Reads |
//! |--------|-------|
//! | [`quality_tier`] | The inputs of the orbit-fit quality tier (`fink_fat_types::quality_tier`) |
//! | [`branch`] | A lineage's best branch and that branch's observations (ADES export) |
//! | [`lifecycle`] | The lineage trash, a lineage's lifecycle, and the admin commands on trashed lineages (the explorer's trash view; it also queues the commands) |
//! | [`nights`] | The per-night history (the explorer's night calendar, the population views' "latest night" filter) |

pub mod branch;
pub mod lifecycle;
pub mod nights;
pub mod quality_tier;
