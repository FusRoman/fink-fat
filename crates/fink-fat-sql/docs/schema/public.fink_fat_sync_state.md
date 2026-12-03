# public.fink_fat_sync_state

## Description

Single-row record of the last write of the trajectory tables: a nightly sync of the streaming pipeline (delta or full rewrite), or a convert. Empty until the first one, or until a `fink-fat db resync` requests one.

## Columns

| Name              | Type                     | Default | Nullable | Children | Parents | Comment                                                                                                                                                       |
| ----------------- | ------------------------ | ------- | -------- | -------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| singleton         | boolean                  | true    | false    |          |         | Always TRUE: makes the table hold at most one row.                                                                                                            |
| last_synced_night | bigint                   |         | true     |          |         | Last night (MJD of its dayObs) whose trajectories were synced; NULL after a convert, which has no notion of a synced night.                                   |
| synced_at         | timestamp with time zone | now()   | false    |          |         | When that write committed.                                                                                                                                    |
| sync_generation   | bigint                   | 0       | false    |          |         | Incremented by every write of the trajectory tables, in the same transaction: readers compare it to notice new data.                                          |
| resync_requested  | boolean                  | false   | false    |          |         | Set by `fink-fat db resync`: the next sync of the streaming pipeline rewrites every row of the trajectory tables instead of applying a delta, then clears it. |
| n_branches        | bigint                   | 0       | false    |          |         | Rows of `branches` after that write.                                                                                                                          |
| n_lineages        | bigint                   | 0       | false    |          |         | Distinct lineages among those branches.                                                                                                                       |
| n_archived        | bigint                   | 0       | false    |          |         | Rows of `archived_trajectories` after that write.                                                                                                             |

## Constraints

| Name                                          | Type        | Definition                |
| --------------------------------------------- | ----------- | ------------------------- |
| fink_fat_sync_state_n_archived_not_null       | n           | NOT NULL n_archived       |
| fink_fat_sync_state_n_branches_not_null       | n           | NOT NULL n_branches       |
| fink_fat_sync_state_n_lineages_not_null       | n           | NOT NULL n_lineages       |
| fink_fat_sync_state_resync_requested_not_null | n           | NOT NULL resync_requested |
| fink_fat_sync_state_singleton_check           | CHECK       | CHECK (singleton)         |
| fink_fat_sync_state_singleton_not_null        | n           | NOT NULL singleton        |
| fink_fat_sync_state_sync_generation_not_null  | n           | NOT NULL sync_generation  |
| fink_fat_sync_state_synced_at_not_null        | n           | NOT NULL synced_at        |
| fink_fat_sync_state_pkey                      | PRIMARY KEY | PRIMARY KEY (singleton)   |

## Indexes

| Name                     | Definition                                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------------------- |
| fink_fat_sync_state_pkey | CREATE UNIQUE INDEX fink_fat_sync_state_pkey ON public.fink_fat_sync_state USING btree (singleton) |

## Relations

```mermaid
erDiagram


"public.fink_fat_sync_state" {
  boolean singleton "Always TRUE: makes the table hold at most one row."
  bigint last_synced_night "Last night (MJD of its dayObs) whose trajectories were synced; NULL after a convert, which has no notion of a synced night."
  timestamp_with_time_zone synced_at "When that write committed."
  bigint sync_generation "Incremented by every write of the trajectory tables, in the same transaction: readers compare it to notice new data."
  boolean resync_requested "Set by `fink-fat db resync`: the next sync of the streaming pipeline rewrites every row of the trajectory tables instead of applying a delta, then clears it."
  bigint n_branches "Rows of `branches` after that write."
  bigint n_lineages "Distinct lineages among those branches."
  bigint n_archived "Rows of `archived_trajectories` after that write."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
