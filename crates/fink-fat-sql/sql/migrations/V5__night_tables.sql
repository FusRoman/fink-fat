-- squawk-ignore-file require-concurrent-index-creation
-- Plain CREATE INDEX: the new tables are created empty in this very
-- transaction, and refinery runs every migration in one transaction, where
-- CREATE INDEX CONCURRENTLY cannot run (it would also not help the
-- observations index below: the stream is stopped during a migration).

-- V5 — per-night tables and one row per lineage.
--
-- FROZEN once released, like every applied migration (refinery checksum):
-- write `V6__<description>.sql` for any further change.
--
-- 1. `fink_fat_ranked_llr`: the cumulative LLR as ranked to choose the best
--    branch of a lineage, the one rule shared by the engine, this database,
--    the explorer and the ADES export (non-finite values count as 0, ties go
--    to the lowest branch_id).
-- 2. `night_summary` and `night_lineage_updates`: what happened during each
--    night (alerts by fate, visits, lineages extended or seeded, lineages
--    trashed or reactivated), written once per night by the sync that
--    publishes it. History: never rewritten, not reloaded by convert.
-- 3. `lineage_overview`: one row per lineage of the trajectory tables, its
--    best branch's figures and its lifecycle, recomputed from `branches`
--    and `lineage_status` in the transaction of every sync and convert.
-- 4. An index on `observations.night_id`, for per-night queries.

-- Lock/statement limits (SET LOCAL: they hold until the end of refinery's
-- migration transaction), as in V3. lock_timeout: fail after 1 min instead
-- of queueing behind a long explorer query, which would also block every
-- query queued behind this one. statement_timeout = 0 (no limit) on
-- purpose: indexing a full `observations` table takes minutes.
SET LOCAL lock_timeout = '1min';
SET LOCAL statement_timeout = 0;

-- ==========================================================================
-- 1. fink_fat_ranked_llr
-- ==========================================================================

CREATE FUNCTION fink_fat_ranked_llr(llr DOUBLE PRECISION)
RETURNS DOUBLE PRECISION
LANGUAGE sql
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN llr IN (
            'NaN'::DOUBLE PRECISION,
            'Infinity'::DOUBLE PRECISION,
            '-Infinity'::DOUBLE PRECISION
        ) THEN 0
        ELSE llr
    END
$$;

COMMENT ON FUNCTION fink_fat_ranked_llr(DOUBLE PRECISION) IS
'branches.cumulative_llr as ranked to choose the best branch of a lineage: unchanged when '
'finite, 0 for NaN and +-Infinity (a numerical failure is no evidence; Postgres would '
'otherwise sort NaN above every number). The best branch of a lineage is the first by '
'ORDER BY fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC, the rule the engine '
'applies too (fink_fat_engine best_branch module).';

-- ==========================================================================
-- 2. night_summary, night_lineage_updates
-- ==========================================================================

CREATE TABLE night_summary (
    night_id BIGINT PRIMARY KEY,
    n_received BIGINT NOT NULL,
    n_accepted BIGINT NOT NULL,
    n_rejected_no_object BIGINT NOT NULL,
    n_rejected_cut BIGINT NOT NULL,
    n_rejected_unconvertible BIGINT NOT NULL,
    n_rejected_duplicate BIGINT NOT NULL,
    n_late BIGINT NOT NULL,
    n_visits BIGINT NOT NULL,
    n_lineages_updated BIGINT NOT NULL,
    n_new_lineages BIGINT NOT NULL,
    n_trashed BIGINT NOT NULL,
    n_reactivated BIGINT NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL,
    CHECK (
        n_received = n_accepted + n_rejected_no_object + n_rejected_cut
        + n_rejected_unconvertible + n_rejected_duplicate + n_late
    )
);

CREATE TABLE night_lineage_updates (
    night_id BIGINT NOT NULL REFERENCES night_summary (night_id) ON DELETE CASCADE,
    lineage_id BIGINT NOT NULL,
    lineage_designation TEXT NOT NULL,
    is_new BOOLEAN NOT NULL,
    PRIMARY KEY (night_id, lineage_id)
);

CREATE INDEX idx_night_lineage_updates_lineage
ON night_lineage_updates (lineage_designation, night_id);

COMMENT ON TABLE night_summary IS
'One row per night published by the streaming pipeline: what happened during it. Written '
'once, by the sync that publishes the night (in its transaction); a row already there is '
'never overwritten. Nights tracked in batch (fink-fat track) have no row.';

COMMENT ON COLUMN night_summary.night_id IS
'The night (MJD of its dayObs), as observations.night_id.';

COMMENT ON COLUMN night_summary.n_received IS
'Alerts received while the night was open, plus those rejected while no night was open just '
'before it. The sum of the six fates below. An alert redelivered by the source after a '
'restart of the pipeline is counted once.';

COMMENT ON COLUMN night_summary.n_accepted IS
'Alerts accepted into the night (the night''s rows of observations).';

COMMENT ON COLUMN night_summary.n_rejected_no_object IS
'Alerts without a diaObjectId (associated with a known solar-system object), out of scope.';

COMMENT ON COLUMN night_summary.n_rejected_cut IS
'Alerts failing a quality cut (stream configuration).';

COMMENT ON COLUMN night_summary.n_rejected_unconvertible IS
'Alerts that could not be converted into an observation (bad flux, coordinates, band...).';

COMMENT ON COLUMN night_summary.n_rejected_duplicate IS
'Alerts with a diaSourceId already accepted during the night.';

COMMENT ON COLUMN night_summary.n_late IS
'Alerts of a night already closed, received while this one was open.';

COMMENT ON COLUMN night_summary.n_visits IS
'Visits advanced by the engine during the night.';

COMMENT ON COLUMN night_summary.n_lineages_updated IS
'Lineages that existed before the night and were extended by one of its observations '
'(night_lineage_updates rows with is_new false).';

COMMENT ON COLUMN night_summary.n_new_lineages IS
'Lineages seeded by the night''s discovery (night_lineage_updates rows with is_new true).';

COMMENT ON COLUMN night_summary.n_trashed IS
'Protected lineages moved to the trash when the night closed (lineage_status).';

COMMENT ON COLUMN night_summary.n_reactivated IS
'Trashed lineages reactivated by an admin command when the night opened '
'(lineage_admin_commands).';

COMMENT ON COLUMN night_summary.synced_at IS
'When the row was written.';

COMMENT ON TABLE night_lineage_updates IS
'The lineages a night extended or seeded, one row per (night, lineage), written with the '
'night''s night_summary row. Only lineages still tracked when the night closed: a branch '
'extended then pruned the same night leaves no row.';

COMMENT ON COLUMN night_lineage_updates.night_id IS
'The night (night_summary.night_id, MJD of its dayObs).';

COMMENT ON COLUMN night_lineage_updates.lineage_id IS
'Engine id of the lineage (branches.lineage_id); unique within a tracking run only.';

COMMENT ON COLUMN night_lineage_updates.lineage_designation IS
'Lineage (branches.lineage_designation, by value: the lineage may since have been archived).';

COMMENT ON COLUMN night_lineage_updates.is_new IS
'true: seeded by the night''s discovery. false: existed before and extended by an '
'observation of the night.';

-- ==========================================================================
-- 3. lineage_overview
-- ==========================================================================

CREATE TABLE lineage_overview (
    lineage_designation TEXT PRIMARY KEY,
    lineage_id BIGINT NOT NULL,
    best_branch_id BIGINT NOT NULL,
    cumulative_llr DOUBLE PRECISION NOT NULL,
    n_real_updates BIGINT NOT NULL,
    arc_length_days DOUBLE PRECISION NOT NULL,
    n_nights BIGINT NOT NULL,
    median_inter_night_dt_days DOUBLE PRECISION,
    n_observations BIGINT NOT NULL,
    well_sampled_nights BIGINT NOT NULL,
    class TEXT NOT NULL CHECK (class IN ('seed', 'young', 'protected')),
    status TEXT NOT NULL CHECK (status IN ('active', 'trashed'))
) WITH (
    autovacuum_vacuum_scale_factor = 0.02,
    autovacuum_analyze_scale_factor = 0.02
);

-- One index per sortable column of the homepage's lineage table, with the
-- primary key as tie-breaker so that a page boundary (keyset pagination)
-- is always unique.
CREATE INDEX idx_lineage_overview_lineage_id
ON lineage_overview (lineage_id, lineage_designation);

CREATE INDEX idx_lineage_overview_cumulative_llr
ON lineage_overview (cumulative_llr, lineage_designation);

CREATE INDEX idx_lineage_overview_n_real_updates
ON lineage_overview (n_real_updates, lineage_designation);

CREATE INDEX idx_lineage_overview_arc_length_days
ON lineage_overview (arc_length_days, lineage_designation);

CREATE INDEX idx_lineage_overview_n_nights
ON lineage_overview (n_nights, lineage_designation);

CREATE INDEX idx_lineage_overview_median_inter_night_dt_days
ON lineage_overview (median_inter_night_dt_days, lineage_designation);

COMMENT ON TABLE lineage_overview IS
'One row per lineage of the trajectory tables (active or trashed): its best branch and the '
'figures the lineage lists sort on, with its lifecycle. Derived from branches and '
'lineage_status, recomputed in the transaction of every sync of the streaming pipeline and '
'of every convert (a row is only rewritten when it changes); never written by hand.';

COMMENT ON COLUMN lineage_overview.lineage_designation IS
'Lineage (branches.lineage_designation).';

COMMENT ON COLUMN lineage_overview.lineage_id IS
'Engine id of the lineage (lineage_status.lineage_id); unique within a tracking run only.';

COMMENT ON COLUMN lineage_overview.best_branch_id IS
'The lineage''s best branch (branches.branch_id): the first by '
'fink_fat_ranked_llr(cumulative_llr) DESC, branch_id ASC.';

COMMENT ON COLUMN lineage_overview.cumulative_llr IS
'The best branch''s fink_fat_ranked_llr(cumulative_llr): its score, 0 when not finite.';

COMMENT ON COLUMN lineage_overview.n_real_updates IS
'The best branch''s branches.n_real_updates.';

COMMENT ON COLUMN lineage_overview.arc_length_days IS
'The best branch''s branches.arc_length_days.';

COMMENT ON COLUMN lineage_overview.n_nights IS
'The best branch''s branches.n_nights.';

COMMENT ON COLUMN lineage_overview.median_inter_night_dt_days IS
'The best branch''s branches.median_inter_night_dt_days; NULL with fewer than two nights.';

COMMENT ON COLUMN lineage_overview.n_observations IS
'The best branch''s branches.n_observations.';

COMMENT ON COLUMN lineage_overview.well_sampled_nights IS
'The best branch''s branches.well_sampled_nights.';

COMMENT ON COLUMN lineage_overview.class IS
'lineage_status.class.';

COMMENT ON COLUMN lineage_overview.status IS
'lineage_status.status.';

-- ==========================================================================
-- 4. observations.night_id
-- ==========================================================================

CREATE INDEX idx_observations_night_id ON observations (night_id);
