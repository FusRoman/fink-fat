//! Read-side SQL text shared by every reader of the tables this crate
//! defines: the `fink-fat submit` CLI (synchronous `postgres`) and the
//! explorer (async `sqlx`).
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
//! | [`nights`] | The per-night history (the explorer's night calendar, the population views' "latest night" filter) |

pub mod branch;
pub mod nights;
pub mod quality_tier;
