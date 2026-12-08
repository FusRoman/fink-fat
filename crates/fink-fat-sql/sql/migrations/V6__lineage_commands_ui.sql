-- squawk-ignore-file require-concurrent-index-creation
-- Plain CREATE INDEX: refinery runs every migration in one transaction, where
-- CREATE INDEX CONCURRENTLY cannot run, and the queue of admin commands holds
-- a handful of rows.

-- V6 — admin commands queued from the explorer.
--
-- FROZEN once released, like every applied migration (refinery checksum):
-- write `V7__<description>.sql` for any further change.
--
-- The explorer's admin instance queues the commands on trashed lineages
-- (V4, `lineage_admin_commands`); the streaming pipeline still applies them
-- when it opens a night.
--
-- 1. `note`: why the admin queued the command, shown in the command history.
--    The admin instance has no user identity, hence no `requested_by`.
-- 2. At most one pending command per lineage, enforced by the database so
--    that two admins acting at once cannot queue contradictory commands
--    (`INSERT … ON CONFLICT DO NOTHING` on this index). The engine would
--    resolve them (the second one finds the lineage out of the trash), but
--    the explorer shows one pending action per lineage.

-- Lock/statement limits (SET LOCAL: they hold until the end of refinery's
-- migration transaction), as in V4. The table is tiny: every statement is
-- instantaneous once its lock is granted.
SET LOCAL lock_timeout = '1min';
SET LOCAL statement_timeout = '1min';

ALTER TABLE lineage_admin_commands
ADD COLUMN note TEXT CHECK (note IS NULL OR char_length(note) <= 500);

COMMENT ON COLUMN lineage_admin_commands.note IS
'Free text written by the admin who queued the command (why it was queued); NULL when none. At '
'most 500 characters.';

CREATE UNIQUE INDEX idx_lineage_admin_commands_one_pending
ON lineage_admin_commands (lineage_designation)
WHERE outcome IS NULL;

COMMENT ON INDEX idx_lineage_admin_commands_one_pending IS
'At most one pending command (outcome NULL) per lineage; the explorer queues with ON CONFLICT DO '
'NOTHING on this index.';
