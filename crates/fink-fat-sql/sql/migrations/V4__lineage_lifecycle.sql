-- squawk-ignore-file require-concurrent-index-creation
-- Plain CREATE INDEX: both tables are created empty in this very transaction.

-- V4 — lineage lifecycle: the class and trash status of every lineage, and
-- the queue of admin commands on trashed lineages.
--
-- FROZEN once released, like every applied migration (refinery checksum):
-- write `V5__<description>.sql` for any further change.
--
-- The engine no longer drops a stale lineage that is "protected" (enough
-- evidence: real updates and nights, thresholds in the engine configuration's
-- `lifecycle` section): it moves it to a trash, kept in its snapshot. The
-- trashed lineage's branches stay in the 6 trajectory tables, so its pages,
-- fits and exports keep working. Seeds and young lineages are still archived
-- or discarded by the engine on their own.
--
-- 1. `lineage_status` mirrors the engine: one row per lineage present in the
--    trajectory tables, written by every sync of the streaming pipeline (by
--    difference with what the table holds) and by every `convert`.
-- 2. `lineage_admin_commands` is the only way to act on a trashed lineage:
--    the engine's snapshot is the reference state and the nightly sync
--    repairs the tables to match it, so a lineage deleted directly in SQL
--    would come back at the next sync. A command is read by the streaming
--    pipeline when it opens a night, applied by the engine, and its outcome
--    is written back in the transaction of the sync that publishes its
--    effect.

-- Lock/statement limits (SET LOCAL: they hold until the end of refinery's
-- migration transaction), as in V2. lock_timeout: fail after 1 min instead of
-- queueing behind a long explorer query, which would also block every query
-- queued behind this one. statement_timeout: both tables are created empty,
-- every statement is a catalogue change, instantaneous.
SET LOCAL lock_timeout = '1min';
SET LOCAL statement_timeout = '1min';

-- ==========================================================================
-- 1. lineage_status
-- ==========================================================================

CREATE TABLE lineage_status (
    lineage_designation TEXT PRIMARY KEY,
    lineage_id BIGINT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'trashed')),
    class TEXT NOT NULL CHECK (class IN ('seed', 'young', 'protected')),
    trashed_at_night BIGINT,
    trash_reason TEXT CHECK (trash_reason IN ('stale_low_llr', 'stale_hard_age')),
    reactivated BOOLEAN NOT NULL DEFAULT FALSE,
    reactivated_at_night BIGINT,
    CHECK ((status = 'trashed') = (trash_reason IS NOT NULL)),
    CHECK (status = 'trashed' OR trashed_at_night IS NULL),
    CHECK (reactivated OR reactivated_at_night IS NULL)
) WITH (
    autovacuum_vacuum_scale_factor = 0.02,
    autovacuum_analyze_scale_factor = 0.02
);

CREATE INDEX idx_lineage_status_trashed
ON lineage_status (trashed_at_night, lineage_designation)
WHERE status = 'trashed';

COMMENT ON TABLE lineage_status IS
'Lifecycle of every lineage present in the trajectory tables (branches.lineage_designation): '
'its class and whether it is tracked or in the trash. Mirrors the engine; written by every '
'sync of the streaming pipeline and by every convert, never by hand (see '
'lineage_admin_commands).';

COMMENT ON COLUMN lineage_status.lineage_designation IS
'Lineage (branches.lineage_designation, by value).';

COMMENT ON COLUMN lineage_status.lineage_id IS
'Engine id of the lineage (branches.lineage_id); unique within a tracking run only.';

COMMENT ON COLUMN lineage_status.status IS
'active: tracked by the engine. trashed: stale and protected, out of tracking until an admin '
'deletes (archives) or reactivates it; its branches stay in the trajectory tables.';

COMMENT ON COLUMN lineage_status.class IS
'seed: never extended since its founding pair. protected: at least the configured real '
'updates and nights (engine configuration, lifecycle section); a stale protected lineage '
'goes to the trash instead of being dropped. young: everything else. Seeds and young '
'lineages are archived or discarded by the engine when stale.';

COMMENT ON COLUMN lineage_status.trashed_at_night IS
'Night (MJD of its dayObs) the lineage went to the trash; NULL when active, or when the night '
'was advanced without a name.';

COMMENT ON COLUMN lineage_status.trash_reason IS
'Why the engine judged it stale: stale_low_llr (coasted max_lineage_lifetime_nights with its '
'score at or below stale_llr_floor), stale_hard_age (coasted hard_stale_nights). NULL when '
'active.';

COMMENT ON COLUMN lineage_status.reactivated IS
'Whether an admin ever reactivated the lineage out of the trash.';

COMMENT ON COLUMN lineage_status.reactivated_at_night IS
'Night (MJD of its dayObs) of the last reactivation; its staleness age counts from there. NULL '
'when never reactivated, or when the night was advanced without a name.';

-- ==========================================================================
-- 2. lineage_admin_commands
-- ==========================================================================

CREATE TABLE lineage_admin_commands (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lineage_designation TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('delete', 'reactivate')),
    requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    outcome TEXT CHECK (outcome IN ('deleted', 'reactivated', 'not_in_trash')),
    applied_at_night BIGINT,
    recorded_at TIMESTAMPTZ,
    CHECK ((outcome IS NULL) = (recorded_at IS NULL)),
    CHECK (outcome IS NOT NULL OR applied_at_night IS NULL)
);

CREATE INDEX idx_lineage_admin_commands_pending
ON lineage_admin_commands (id)
WHERE outcome IS NULL;

CREATE INDEX idx_lineage_admin_commands_lineage
ON lineage_admin_commands (lineage_designation, id);

COMMENT ON TABLE lineage_admin_commands IS
'Queue of admin commands on trashed lineages. Inserted by an admin; read by the streaming '
'pipeline when it opens a night (pending: outcome NULL, in id order), applied by the engine, '
'and completed by the sync that publishes the night, in the same transaction. A command is '
'applied once: the engine also remembers the commands it applied until a sync recorded them.';

COMMENT ON COLUMN lineage_admin_commands.id IS
'Command identifier, assigned by the database: commands are applied in id order.';

COMMENT ON COLUMN lineage_admin_commands.lineage_designation IS
'Lineage targeted (lineage_status.lineage_designation, by value).';

COMMENT ON COLUMN lineage_admin_commands.action IS
'delete: archive the trashed lineage (archived_trajectories) and drop it from the trash and '
'the trajectory tables. reactivate: track it again, its staleness age counted from the '
'reactivation; it goes back to the trash if it goes stale again.';

COMMENT ON COLUMN lineage_admin_commands.requested_at IS
'When the command was queued.';

COMMENT ON COLUMN lineage_admin_commands.outcome IS
'What applying it did: deleted, reactivated, or not_in_trash (no trashed lineage with this '
'designation: unknown, tracked, or already taken out by an earlier command). NULL while '
'pending.';

COMMENT ON COLUMN lineage_admin_commands.applied_at_night IS
'Night (MJD of its dayObs) at whose opening the engine applied it; NULL while pending, or when '
'the night was advanced without a name.';

COMMENT ON COLUMN lineage_admin_commands.recorded_at IS
'When its outcome was written; NULL while pending.';
