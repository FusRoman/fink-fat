# public.night_summary

## Description

One row per night published by the streaming pipeline: what happened during it. Written once, by the sync that publishes the night (in its transaction); a row already there is never overwritten. Nights tracked in batch (fink-fat track) have no row.

## Columns

| Name                     | Type                     | Default | Nullable | Children                                                        | Parents | Comment                                                                                                                                                                                                                   |
| ------------------------ | ------------------------ | ------- | -------- | --------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| night_id                 | bigint                   |         | false    | [public.night_lineage_updates](public.night_lineage_updates.md) |         | The night (MJD of its dayObs), as observations.night_id.                                                                                                                                                                  |
| n_received               | bigint                   |         | false    |                                                                 |         | Alerts received while the night was open, plus those rejected while no night was open just before it. The sum of the six fates below. An alert redelivered by the source after a restart of the pipeline is counted once. |
| n_accepted               | bigint                   |         | false    |                                                                 |         | Alerts accepted into the night (the night's rows of observations).                                                                                                                                                        |
| n_rejected_no_object     | bigint                   |         | false    |                                                                 |         | Alerts without a diaObjectId (associated with a known solar-system object), out of scope.                                                                                                                                 |
| n_rejected_cut           | bigint                   |         | false    |                                                                 |         | Alerts failing a quality cut (stream configuration).                                                                                                                                                                      |
| n_rejected_unconvertible | bigint                   |         | false    |                                                                 |         | Alerts that could not be converted into an observation (bad flux, coordinates, band...).                                                                                                                                  |
| n_rejected_duplicate     | bigint                   |         | false    |                                                                 |         | Alerts with a diaSourceId already accepted during the night.                                                                                                                                                              |
| n_late                   | bigint                   |         | false    |                                                                 |         | Alerts of a night already closed, received while this one was open.                                                                                                                                                       |
| n_visits                 | bigint                   |         | false    |                                                                 |         | Visits advanced by the engine during the night.                                                                                                                                                                           |
| n_lineages_updated       | bigint                   |         | false    |                                                                 |         | Lineages that existed before the night and were extended by one of its observations (night_lineage_updates rows with is_new false).                                                                                       |
| n_new_lineages           | bigint                   |         | false    |                                                                 |         | Lineages seeded by the night's discovery (night_lineage_updates rows with is_new true).                                                                                                                                   |
| n_trashed                | bigint                   |         | false    |                                                                 |         | Protected lineages moved to the trash when the night closed (lineage_status).                                                                                                                                             |
| n_reactivated            | bigint                   |         | false    |                                                                 |         | Trashed lineages reactivated by an admin command when the night opened (lineage_admin_commands).                                                                                                                          |
| synced_at                | timestamp with time zone |         | false    |                                                                 |         | When the row was written.                                                                                                                                                                                                 |

## Constraints

| Name                                            | Type        | Definition                                                                                                                                     |
| ----------------------------------------------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| night_summary_check                             | CHECK       | CHECK ((n_received = (((((n_accepted + n_rejected_no_object) + n_rejected_cut) + n_rejected_unconvertible) + n_rejected_duplicate) + n_late))) |
| night_summary_n_accepted_not_null               | n           | NOT NULL n_accepted                                                                                                                            |
| night_summary_n_late_not_null                   | n           | NOT NULL n_late                                                                                                                                |
| night_summary_n_lineages_updated_not_null       | n           | NOT NULL n_lineages_updated                                                                                                                    |
| night_summary_n_new_lineages_not_null           | n           | NOT NULL n_new_lineages                                                                                                                        |
| night_summary_n_reactivated_not_null            | n           | NOT NULL n_reactivated                                                                                                                         |
| night_summary_n_received_not_null               | n           | NOT NULL n_received                                                                                                                            |
| night_summary_n_rejected_cut_not_null           | n           | NOT NULL n_rejected_cut                                                                                                                        |
| night_summary_n_rejected_duplicate_not_null     | n           | NOT NULL n_rejected_duplicate                                                                                                                  |
| night_summary_n_rejected_no_object_not_null     | n           | NOT NULL n_rejected_no_object                                                                                                                  |
| night_summary_n_rejected_unconvertible_not_null | n           | NOT NULL n_rejected_unconvertible                                                                                                              |
| night_summary_n_trashed_not_null                | n           | NOT NULL n_trashed                                                                                                                             |
| night_summary_n_visits_not_null                 | n           | NOT NULL n_visits                                                                                                                              |
| night_summary_night_id_not_null                 | n           | NOT NULL night_id                                                                                                                              |
| night_summary_synced_at_not_null                | n           | NOT NULL synced_at                                                                                                                             |
| night_summary_pkey                              | PRIMARY KEY | PRIMARY KEY (night_id)                                                                                                                         |

## Indexes

| Name               | Definition                                                                            |
| ------------------ | ------------------------------------------------------------------------------------- |
| night_summary_pkey | CREATE UNIQUE INDEX night_summary_pkey ON public.night_summary USING btree (night_id) |

## Relations

```mermaid
erDiagram

"public.night_lineage_updates" }o--|| "public.night_summary" : "FOREIGN KEY (night_id) REFERENCES night_summary(night_id) ON DELETE CASCADE"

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
"public.night_lineage_updates" {
  bigint night_id FK "The night (night_summary.night_id, MJD of its dayObs)."
  bigint lineage_id "Engine id of the lineage (branches.lineage_id); unique within a tracking run only."
  text lineage_designation "Lineage (branches.lineage_designation, by value: the lineage may since have been archived)."
  boolean is_new "true: seeded by the night's discovery. false: existed before and extended by an observation of the night."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
