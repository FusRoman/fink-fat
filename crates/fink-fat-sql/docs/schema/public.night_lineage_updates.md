# public.night_lineage_updates

## Description

The lineages a night extended or seeded, one row per (night, lineage), written with the night's night_summary row. Only lineages still tracked when the night closed: a branch extended then pruned the same night leaves no row.

## Columns

| Name                | Type    | Default | Nullable | Children | Parents                                         | Comment                                                                                                   |
| ------------------- | ------- | ------- | -------- | -------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| night_id            | bigint  |         | false    |          | [public.night_summary](public.night_summary.md) | The night (night_summary.night_id, MJD of its dayObs).                                                    |
| lineage_id          | bigint  |         | false    |          |                                                 | Engine id of the lineage (branches.lineage_id); unique within a tracking run only.                        |
| lineage_designation | text    |         | false    |          |                                                 | Lineage (branches.lineage_designation, by value: the lineage may since have been archived).               |
| is_new              | boolean |         | false    |          |                                                 | true: seeded by the night's discovery. false: existed before and extended by an observation of the night. |

## Constraints

| Name                                               | Type        | Definition                                                                  |
| -------------------------------------------------- | ----------- | --------------------------------------------------------------------------- |
| night_lineage_updates_is_new_not_null              | n           | NOT NULL is_new                                                             |
| night_lineage_updates_lineage_designation_not_null | n           | NOT NULL lineage_designation                                                |
| night_lineage_updates_lineage_id_not_null          | n           | NOT NULL lineage_id                                                         |
| night_lineage_updates_night_id_not_null            | n           | NOT NULL night_id                                                           |
| night_lineage_updates_night_id_fkey                | FOREIGN KEY | FOREIGN KEY (night_id) REFERENCES night_summary(night_id) ON DELETE CASCADE |
| night_lineage_updates_pkey                         | PRIMARY KEY | PRIMARY KEY (night_id, lineage_id)                                          |

## Indexes

| Name                              | Definition                                                                                                                 |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| night_lineage_updates_pkey        | CREATE UNIQUE INDEX night_lineage_updates_pkey ON public.night_lineage_updates USING btree (night_id, lineage_id)          |
| idx_night_lineage_updates_lineage | CREATE INDEX idx_night_lineage_updates_lineage ON public.night_lineage_updates USING btree (lineage_designation, night_id) |

## Relations

```mermaid
erDiagram

"public.night_lineage_updates" }o--|| "public.night_summary" : "FOREIGN KEY (night_id) REFERENCES night_summary(night_id) ON DELETE CASCADE"

"public.night_lineage_updates" {
  bigint night_id FK "The night (night_summary.night_id, MJD of its dayObs)."
  bigint lineage_id "Engine id of the lineage (branches.lineage_id); unique within a tracking run only."
  text lineage_designation "Lineage (branches.lineage_designation, by value: the lineage may since have been archived)."
  boolean is_new "true: seeded by the night's discovery. false: existed before and extended by an observation of the night."
}
"public.night_summary" {
  bigint night_id "The night (MJD of its dayObs), as observations.night_id."
  bigint n_received "Alerts received while the night was open, plus those rejected while no night was open just before it. The sum of the six fates below. An alert redelivered by the source after a restart of the pipeline is counted once."
  bigint n_accepted "Alerts accepted into the night (the night's rows of observations)."
  bigint n_rejected_no_object "Alerts without a diaObjectId (associated with a known solar-system object), out of scope."
  bigint n_rejected_cut "Alerts failing a quality cut (stream configuration)."
  bigint n_rejected_unconvertible "Alerts that could not be converted into an observation (bad flux, coordinates, band...)."
  bigint n_rejected_duplicate "Alerts with a diaSourceId already accepted during the night."
  bigint n_late "Alerts of a night already closed, received while this one was open."
  bigint n_visits "Visits advanced by the engine during the night."
  bigint n_lineages_updated "Lineages that existed before the night and were extended by one of its observations (night_lineage_updates rows with is_new false)."
  bigint n_new_lineages "Lineages seeded by the night's discovery (night_lineage_updates rows with is_new true)."
  bigint n_trashed "Protected lineages moved to the trash when the night closed (lineage_status)."
  bigint n_reactivated "Trashed lineages reactivated by an admin command when the night opened (lineage_admin_commands)."
  timestamp_with_time_zone synced_at "When the row was written."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
