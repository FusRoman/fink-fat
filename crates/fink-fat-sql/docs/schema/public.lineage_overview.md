# public.lineage_overview

## Description

One row per lineage of the trajectory tables (active or trashed): its best branch and the figures the lineage lists sort on, with its lifecycle. Derived from branches and lineage_status, recomputed in the transaction of every sync of the streaming pipeline and of every convert (a row is only rewritten when it changes); never written by hand.

## Columns

| Name                       | Type             | Default | Nullable | Children | Parents | Comment                                                                                                               |
| -------------------------- | ---------------- | ------- | -------- | -------- | ------- | --------------------------------------------------------------------------------------------------------------------- |
| lineage_designation        | text             |         | false    |          |         | Lineage (branches.lineage_designation).                                                                               |
| lineage_id                 | bigint           |         | false    |          |         | Engine id of the lineage (lineage_status.lineage_id); unique within a tracking run only.                              |
| best_branch_id             | bigint           |         | false    |          |         | The lineage's best branch (branches.branch_id): the first by fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC. |
| cumulative_llr             | double precision |         | false    |          |         | The best branch's fink_fat_ranked_llr(cumulative_llr): its score, 0 when not finite.                                  |
| n_real_updates             | bigint           |         | false    |          |         | The best branch's branches.n_real_updates.                                                                            |
| arc_length_days            | double precision |         | false    |          |         | The best branch's branches.arc_length_days.                                                                           |
| n_nights                   | bigint           |         | false    |          |         | The best branch's branches.n_nights.                                                                                  |
| median_inter_night_dt_days | double precision |         | true     |          |         | The best branch's branches.median_inter_night_dt_days; NULL with fewer than two nights.                               |
| n_observations             | bigint           |         | false    |          |         | The best branch's branches.n_observations.                                                                            |
| well_sampled_nights        | bigint           |         | false    |          |         | The best branch's branches.well_sampled_nights.                                                                       |
| class                      | text             |         | false    |          |         | lineage_status.class.                                                                                                 |
| status                     | text             |         | false    |          |         | lineage_status.status.                                                                                                |

## Constraints

| Name                                          | Type        | Definition                                                                    |
| --------------------------------------------- | ----------- | ----------------------------------------------------------------------------- |
| lineage_overview_arc_length_days_not_null     | n           | NOT NULL arc_length_days                                                      |
| lineage_overview_best_branch_id_not_null      | n           | NOT NULL best_branch_id                                                       |
| lineage_overview_class_check                  | CHECK       | CHECK ((class = ANY (ARRAY['seed'::text, 'young'::text, 'protected'::text]))) |
| lineage_overview_class_not_null               | n           | NOT NULL class                                                                |
| lineage_overview_cumulative_llr_not_null      | n           | NOT NULL cumulative_llr                                                       |
| lineage_overview_lineage_designation_not_null | n           | NOT NULL lineage_designation                                                  |
| lineage_overview_lineage_id_not_null          | n           | NOT NULL lineage_id                                                           |
| lineage_overview_n_nights_not_null            | n           | NOT NULL n_nights                                                             |
| lineage_overview_n_observations_not_null      | n           | NOT NULL n_observations                                                       |
| lineage_overview_n_real_updates_not_null      | n           | NOT NULL n_real_updates                                                       |
| lineage_overview_status_check                 | CHECK       | CHECK ((status = ANY (ARRAY['active'::text, 'trashed'::text])))               |
| lineage_overview_status_not_null              | n           | NOT NULL status                                                               |
| lineage_overview_well_sampled_nights_not_null | n           | NOT NULL well_sampled_nights                                                  |
| lineage_overview_pkey                         | PRIMARY KEY | PRIMARY KEY (lineage_designation)                                             |

## Indexes

| Name                                            | Definition                                                                                                                                            |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| lineage_overview_pkey                           | CREATE UNIQUE INDEX lineage_overview_pkey ON public.lineage_overview USING btree (lineage_designation)                                                |
| idx_lineage_overview_lineage_id                 | CREATE INDEX idx_lineage_overview_lineage_id ON public.lineage_overview USING btree (lineage_id, lineage_designation)                                 |
| idx_lineage_overview_cumulative_llr             | CREATE INDEX idx_lineage_overview_cumulative_llr ON public.lineage_overview USING btree (cumulative_llr, lineage_designation)                         |
| idx_lineage_overview_n_real_updates             | CREATE INDEX idx_lineage_overview_n_real_updates ON public.lineage_overview USING btree (n_real_updates, lineage_designation)                         |
| idx_lineage_overview_arc_length_days            | CREATE INDEX idx_lineage_overview_arc_length_days ON public.lineage_overview USING btree (arc_length_days, lineage_designation)                       |
| idx_lineage_overview_n_nights                   | CREATE INDEX idx_lineage_overview_n_nights ON public.lineage_overview USING btree (n_nights, lineage_designation)                                     |
| idx_lineage_overview_median_inter_night_dt_days | CREATE INDEX idx_lineage_overview_median_inter_night_dt_days ON public.lineage_overview USING btree (median_inter_night_dt_days, lineage_designation) |

## Relations

```mermaid
erDiagram


"public.lineage_overview" {
  text lineage_designation "Lineage (branches.lineage_designation)."
  bigint lineage_id "Engine id of the lineage (lineage_status.lineage_id); unique within a tracking run only."
  bigint best_branch_id "The lineage's best branch (branches.branch_id): the first by fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC."
  double_precision cumulative_llr "The best branch's fink_fat_ranked_llr(cumulative_llr): its score, 0 when not finite."
  bigint n_real_updates "The best branch's branches.n_real_updates."
  double_precision arc_length_days "The best branch's branches.arc_length_days."
  bigint n_nights "The best branch's branches.n_nights."
  double_precision median_inter_night_dt_days "The best branch's branches.median_inter_night_dt_days; NULL with fewer than two nights."
  bigint n_observations "The best branch's branches.n_observations."
  bigint well_sampled_nights "The best branch's branches.well_sampled_nights."
  text class "lineage_status.class."
  text status "lineage_status.status."
}
```

---

> Generated by [tbls](https://github.com/k1LoW/tbls)
