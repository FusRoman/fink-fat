# public.lineage_status

## Description

Lifecycle of every lineage present in the trajectory tables (branches.lineage_designation): its class and whether it is tracked or in the trash. Mirrors the engine; written by every sync of the streaming pipeline and by every convert, never by hand (see lineage_admin_commands).

## Columns

| Name                 | Type    | Default | Nullable | Children | Parents | Comment                                                                                                                                                                                                                                                                                                                        |
| -------------------- | ------- | ------- | -------- | -------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| lineage_designation  | text    |         | false    |          |         | Lineage (branches.lineage_designation, by value).                                                                                                                                                                                                                                                                              |
| lineage_id           | bigint  |         | false    |          |         | Engine id of the lineage (branches.lineage_id); unique within a tracking run only.                                                                                                                                                                                                                                             |
| status               | text    |         | false    |          |         | active: tracked by the engine. trashed: stale and protected, out of tracking until an admin deletes (archives) or reactivates it; its branches stay in the trajectory tables.                                                                                                                                                  |
| class                | text    |         | false    |          |         | seed: never extended since its founding pair. protected: at least the configured real updates and nights (engine configuration, lifecycle section); a stale protected lineage goes to the trash instead of being dropped. young: everything else. Seeds and young lineages are archived or discarded by the engine when stale. |
| trashed_at_night     | bigint  |         | true     |          |         | Night (MJD of its dayObs) the lineage went to the trash; NULL when active, or when the night was advanced without a name.                                                                                                                                                                                                      |
| trash_reason         | text    |         | true     |          |         | Why the engine judged it stale: stale_low_llr (coasted max_lineage_lifetime_nights with its score at or below stale_llr_floor), stale_hard_age (coasted hard_stale_nights). NULL when active.                                                                                                                                  |
| reactivated          | boolean | false   | false    |          |         | Whether an admin ever reactivated the lineage out of the trash.                                                                                                                                                                                                                                                                |
| reactivated_at_night | bigint  |         | true     |          |         | Night (MJD of its dayObs) of the last reactivation; its staleness age counts from there. NULL when never reactivated, or when the night was advanced without a name.                                                                                                                                                           |

## Constraints

| Name                                        | Type        | Definition                                                                          |
| ------------------------------------------- | ----------- | ----------------------------------------------------------------------------------- |
| lineage_status_check                        | CHECK       | CHECK (((status = 'trashed'::text) = (trash_reason IS NOT NULL)))                   |
| lineage_status_check1                       | CHECK       | CHECK (((status = 'trashed'::text) OR (trashed_at_night IS NULL)))                  |
| lineage_status_check2                       | CHECK       | CHECK ((reactivated OR (reactivated_at_night IS NULL)))                             |
| lineage_status_class_check                  | CHECK       | CHECK ((class = ANY (ARRAY['seed'::text, 'young'::text, 'protected'::text])))       |
| lineage_status_class_not_null               | n           | NOT NULL class                                                                      |
| lineage_status_lineage_designation_not_null | n           | NOT NULL lineage_designation                                                        |
| lineage_status_lineage_id_not_null          | n           | NOT NULL lineage_id                                                                 |
| lineage_status_reactivated_not_null         | n           | NOT NULL reactivated                                                                |
| lineage_status_status_check                 | CHECK       | CHECK ((status = ANY (ARRAY['active'::text, 'trashed'::text])))                     |
| lineage_status_status_not_null              | n           | NOT NULL status                                                                     |
| lineage_status_trash_reason_check           | CHECK       | CHECK ((trash_reason = ANY (ARRAY['stale_low_llr'::text, 'stale_hard_age'::text]))) |
| lineage_status_pkey                         | PRIMARY KEY | PRIMARY KEY (lineage_designation)                                                   |

## Indexes

| Name                       | Definition                                                                                                                                            |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| lineage_status_pkey        | CREATE UNIQUE INDEX lineage_status_pkey ON public.lineage_status USING btree (lineage_designation)                                                    |
| idx_lineage_status_trashed | CREATE INDEX idx_lineage_status_trashed ON public.lineage_status USING btree (trashed_at_night, lineage_designation) WHERE (status = 'trashed'::text) |

## Relations

```mermaid
erDiagram


"public.lineage_status" {
  text lineage_designation "Lineage (branches.lineage_designation, by value)."
  bigint lineage_id "Engine id of the lineage (branches.lineage_id); unique within a tracking run only."
  text status "active: tracked by the engine. trashed: stale and protected, out of tracking until an admin deletes (archives) or reactivates it; its branches stay in the trajectory tables."
  text class "seed: never extended since its founding pair. protected: at least the configured real updates and nights (engine configuration, lifecycle section); a stale protected lineage goes to the trash instead of being dropped. young: everything else. Seeds and young lineages are archived or discarded by the engine when stale."
  bigint trashed_at_night "Night (MJD of its dayObs) the lineage went to the trash; NULL when active, or when the night was advanced without a name."
  text trash_reason "Why the engine judged it stale: stale_low_llr (coasted max_lineage_lifetime_nights with its score at or below stale_llr_floor), stale_hard_age (coasted hard_stale_nights). NULL when active."
  boolean reactivated "Whether an admin ever reactivated the lineage out of the trash."
  bigint reactivated_at_night "Night (MJD of its dayObs) of the last reactivation; its staleness age counts from there. NULL when never reactivated, or when the night was advanced without a name."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
