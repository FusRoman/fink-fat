# public.lineage_admin_commands

## Description

Queue of admin commands on trashed lineages. Inserted by an admin; read by the streaming pipeline when it opens a night (pending: outcome NULL, in id order), applied by the engine, and completed by the sync that publishes the night, in the same transaction. A command is applied once: the engine also remembers the commands it applied until a sync recorded them.

## Columns

| Name                | Type                     | Default | Nullable | Children | Parents | Comment                                                                                                                                                                                                                                          |
| ------------------- | ------------------------ | ------- | -------- | -------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| id                  | bigint                   |         | false    |          |         | Command identifier, assigned by the database: commands are applied in id order.                                                                                                                                                                  |
| lineage_designation | text                     |         | false    |          |         | Lineage targeted (lineage_status.lineage_designation, by value).                                                                                                                                                                                 |
| action              | text                     |         | false    |          |         | delete: archive the trashed lineage (archived_trajectories) and drop it from the trash and the trajectory tables. reactivate: track it again, its staleness age counted from the reactivation; it goes back to the trash if it goes stale again. |
| requested_at        | timestamp with time zone | now()   | false    |          |         | When the command was queued.                                                                                                                                                                                                                     |
| outcome             | text                     |         | true     |          |         | What applying it did: deleted, reactivated, or not_in_trash (no trashed lineage with this designation: unknown, tracked, or already taken out by an earlier command). NULL while pending.                                                        |
| applied_at_night    | bigint                   |         | true     |          |         | Night (MJD of its dayObs) at whose opening the engine applied it; NULL while pending, or when the night was advanced without a name.                                                                                                             |
| recorded_at         | timestamp with time zone |         | true     |          |         | When its outcome was written; NULL while pending.                                                                                                                                                                                                |
| note                | text                     |         | true     |          |         | Free text written by the admin who queued the command (why it was queued); NULL when none. At most 500 characters.                                                                                                                               |

## Constraints

| Name                                                | Type        | Definition                                                                                  |
| --------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------- |
| lineage_admin_commands_action_check                 | CHECK       | CHECK ((action = ANY (ARRAY['delete'::text, 'reactivate'::text])))                          |
| lineage_admin_commands_action_not_null              | n           | NOT NULL action                                                                             |
| lineage_admin_commands_check                        | CHECK       | CHECK (((outcome IS NULL) = (recorded_at IS NULL)))                                         |
| lineage_admin_commands_check1                       | CHECK       | CHECK (((outcome IS NOT NULL) OR (applied_at_night IS NULL)))                               |
| lineage_admin_commands_id_not_null                  | n           | NOT NULL id                                                                                 |
| lineage_admin_commands_lineage_designation_not_null | n           | NOT NULL lineage_designation                                                                |
| lineage_admin_commands_note_check                   | CHECK       | CHECK (((note IS NULL) OR (char_length(note) <= 500)))                                      |
| lineage_admin_commands_outcome_check                | CHECK       | CHECK ((outcome = ANY (ARRAY['deleted'::text, 'reactivated'::text, 'not_in_trash'::text]))) |
| lineage_admin_commands_requested_at_not_null        | n           | NOT NULL requested_at                                                                       |
| lineage_admin_commands_pkey                         | PRIMARY KEY | PRIMARY KEY (id)                                                                            |

## Indexes

| Name                                   | Definition                                                                                                                                            | Comment                                                                                                                |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| lineage_admin_commands_pkey            | CREATE UNIQUE INDEX lineage_admin_commands_pkey ON public.lineage_admin_commands USING btree (id)                                                     |                                                                                                                        |
| idx_lineage_admin_commands_pending     | CREATE INDEX idx_lineage_admin_commands_pending ON public.lineage_admin_commands USING btree (id) WHERE (outcome IS NULL)                             |                                                                                                                        |
| idx_lineage_admin_commands_lineage     | CREATE INDEX idx_lineage_admin_commands_lineage ON public.lineage_admin_commands USING btree (lineage_designation, id)                                |                                                                                                                        |
| idx_lineage_admin_commands_one_pending | CREATE UNIQUE INDEX idx_lineage_admin_commands_one_pending ON public.lineage_admin_commands USING btree (lineage_designation) WHERE (outcome IS NULL) | At most one pending command (outcome NULL) per lineage; the explorer queues with ON CONFLICT DO NOTHING on this index. |

## Relations

```mermaid
erDiagram


"public.lineage_admin_commands" {
  bigint id "Command identifier, assigned by the database: commands are applied in id order."
  text lineage_designation "Lineage targeted (lineage_status.lineage_designation, by value)."
  text action "delete: archive the trashed lineage (archived_trajectories) and drop it from the trash and the trajectory tables. reactivate: track it again, its staleness age counted from the reactivation; it goes back to the trash if it goes stale again."
  timestamp_with_time_zone requested_at "When the command was queued."
  text outcome "What applying it did: deleted, reactivated, or not_in_trash (no trashed lineage with this designation: unknown, tracked, or already taken out by an earlier command). NULL while pending."
  bigint applied_at_night "Night (MJD of its dayObs) at whose opening the engine applied it; NULL while pending, or when the night was advanced without a name."
  timestamp_with_time_zone recorded_at "When its outcome was written; NULL while pending."
  text note "Free text written by the admin who queued the command (why it was queued); NULL when none. At most 500 characters."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
