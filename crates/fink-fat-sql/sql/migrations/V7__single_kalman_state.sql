-- squawk-ignore-file ban-drop-table, ban-drop-column, prefer-bigint-over-int
-- squawk-ignore-file renaming-table, renaming-object
-- ban-drop-table: the dropped tables hold derived data only, a projection of
-- the engine's snapshot, and their content is carried over (see "1.").
-- renaming-*: the previous `kf_state` and its primary key step aside for the
-- new ones within refinery's single migration transaction, so no reader ever
-- sees the name missing.
-- ban-drop-column: `kalman_gain` is read by no client. INTEGER is deliberate,
-- as in V3: `absolute_magnitude_sample_count` is written by the binary COPY
-- as INT4 (src/copy.rs) and read as i32 by the explorer.

-- V7 — one Kalman filter per branch.
--
-- FROZEN once released, like every applied migration (refinery checksum):
-- write `V8__<description>.sql` for any further change.
--
-- A branch used to carry a bank of Kalman filters, one per (ρ, ρ̇)
-- hypothesis, hence three tables per branch on top of `branches`: `kf_bank`
-- (the bank's summary), `hypotheses` (one row per filter) and `kf_state`
-- (each filter's state), plus `branch_best_state`, a copy of the best
-- filter's state for the explorer's homepage. A branch now carries a single
-- filter started from a preliminary orbit. Hence:
--
-- 1. `kf_state` is keyed by `branch_id` and absorbs the columns of
--    `kf_bank`. The rows of the previous tables are carried over: each
--    branch keeps the state of its best hypothesis (largest `log_weight`;
--    since the bank was removed, a branch has a single one).
-- 2. `hypotheses`, `kf_bank` and `branch_best_state` are dropped: one row of
--    `kf_state` per branch is what the homepage reads now.
-- 3. `kalman_gain` is dropped from `kf_state` and `archived_trajectories`:
--    the engine no longer keeps the gain of the last update.

-- Lock/statement limits (SET LOCAL: they hold until the end of the
-- migration transaction). statement_timeout = 0 (no limit) on purpose:
-- carrying `kf_state` over rewrites one row per branch.
SET LOCAL lock_timeout = '1min';
SET LOCAL statement_timeout = 0;

-- ==========================================================================
-- 1. kf_state, one row per branch
-- ==========================================================================

-- The previous table steps aside first: its primary key index holds the
-- name the new one takes.
ALTER TABLE kf_state RENAME TO kf_state_v6;
ALTER INDEX kf_state_pkey RENAME TO kf_state_v6_pkey;

CREATE TABLE kf_state (
    branch_id BIGINT PRIMARY KEY REFERENCES branches (branch_id),
    n_steps BIGINT NOT NULL,
    absolute_magnitude_estimate DOUBLE PRECISION,
    absolute_magnitude_sample_count INTEGER NOT NULL,
    ra DOUBLE PRECISION NOT NULL,
    dec DOUBLE PRECISION NOT NULL,
    ra_dot DOUBLE PRECISION NOT NULL,
    dec_dot DOUBLE PRECISION NOT NULL,
    rho DOUBLE PRECISION NOT NULL,
    rho_dot DOUBLE PRECISION NOT NULL,
    covariance DOUBLE PRECISION[] NOT NULL,
    epoch DOUBLE PRECISION NOT NULL,
    r_obs_x DOUBLE PRECISION NOT NULL,
    r_obs_y DOUBLE PRECISION NOT NULL,
    r_obs_z DOUBLE PRECISION NOT NULL,
    v_obs_x DOUBLE PRECISION NOT NULL,
    v_obs_y DOUBLE PRECISION NOT NULL,
    v_obs_z DOUBLE PRECISION NOT NULL,
    universal_anomaly DOUBLE PRECISION,
    nis_ema DOUBLE PRECISION,
    dynamic_family TEXT NOT NULL,
    semi_major_axis DOUBLE PRECISION NOT NULL,
    eccentricity DOUBLE PRECISION NOT NULL
) WITH (autovacuum_vacuum_scale_factor = 0.02, autovacuum_analyze_scale_factor = 0.02);

INSERT INTO kf_state (
    branch_id, n_steps, absolute_magnitude_estimate, absolute_magnitude_sample_count,
    ra, dec, ra_dot, dec_dot, rho, rho_dot, covariance, epoch,
    r_obs_x, r_obs_y, r_obs_z, v_obs_x, v_obs_y, v_obs_z,
    universal_anomaly, nis_ema, dynamic_family, semi_major_axis, eccentricity
)
SELECT DISTINCT ON (h.branch_id)
    h.branch_id,
    b.n_steps,
    b.absolute_magnitude_estimate,
    b.absolute_magnitude_sample_count,
    s.ra,
    s.dec,
    s.ra_dot,
    s.dec_dot,
    s.rho,
    s.rho_dot,
    s.covariance,
    s.epoch,
    s.r_obs_x,
    s.r_obs_y,
    s.r_obs_z,
    s.v_obs_x,
    s.v_obs_y,
    s.v_obs_z,
    s.universal_anomaly,
    s.nis_ema,
    s.dynamic_family,
    s.semi_major_axis,
    s.eccentricity
FROM hypotheses AS h
INNER JOIN kf_state_v6 AS s ON h.hypothesis_id = s.hypothesis_id
INNER JOIN kf_bank AS b ON h.branch_id = b.branch_id
ORDER BY h.branch_id ASC, h.log_weight DESC, h.hypothesis_id ASC;

-- ==========================================================================
-- 2. The bank tables
-- ==========================================================================

-- One statement, so their foreign keys never get in the way.
DROP TABLE branch_best_state, kf_state_v6, hypotheses, kf_bank;

-- ==========================================================================
-- 3. The Kalman gain
-- ==========================================================================

ALTER TABLE archived_trajectories DROP COLUMN kalman_gain;

-- Documentation of the table above, read by `psql \d+`, pgAdmin and the
-- generated schema docs (crates/fink-fat-sql/docs/schema, see the README).

COMMENT ON TABLE kf_state IS
'One row per branch: the state of its Kalman filter in attributable coordinates '
'(α, δ, α̇, δ̇, ρ, ρ̇), its covariance, the dynamical family of the implied orbit, and the '
'running absolute magnitude.';

COMMENT ON COLUMN kf_state.branch_id IS
'The branch (FK to branches).';

COMMENT ON COLUMN kf_state.n_steps IS
'Number of Kalman updates the filter consumed: every detection of the track but the first.';

COMMENT ON COLUMN kf_state.absolute_magnitude_estimate IS
'Running estimate of the absolute magnitude H (with H-G phase correction); NULL before the '
'first real observation.';

COMMENT ON COLUMN kf_state.absolute_magnitude_sample_count IS
'Number of observations folded into absolute_magnitude_estimate.';

COMMENT ON COLUMN kf_state.ra IS
'Right ascension α of the attributable state, rad (equatorial J2000).';

COMMENT ON COLUMN kf_state.dec IS
'Declination δ of the attributable state, rad.';

COMMENT ON COLUMN kf_state.ra_dot IS
'Rate of α, rad/day.';

COMMENT ON COLUMN kf_state.dec_dot IS
'Rate of δ, rad/day.';

COMMENT ON COLUMN kf_state.rho IS
'Topocentric range ρ, AU.';

COMMENT ON COLUMN kf_state.rho_dot IS
'Topocentric range rate, AU/day.';

COMMENT ON COLUMN kf_state.covariance IS
'6×6 state covariance in attributable space (α, δ, α̇, δ̇, ρ, ρ̇), row-major, 36 values.';

COMMENT ON COLUMN kf_state.epoch IS
'Epoch of the state, MJD TT.';

COMMENT ON COLUMN kf_state.r_obs_x IS
'Heliocentric observer position x at epoch, AU (ecliptic J2000).';

COMMENT ON COLUMN kf_state.r_obs_y IS
'Heliocentric observer position y at epoch, AU (ecliptic J2000).';

COMMENT ON COLUMN kf_state.r_obs_z IS
'Heliocentric observer position z at epoch, AU (ecliptic J2000).';

COMMENT ON COLUMN kf_state.v_obs_x IS
'Heliocentric observer velocity x at epoch, AU/day (ecliptic J2000).';

COMMENT ON COLUMN kf_state.v_obs_y IS
'Heliocentric observer velocity y at epoch, AU/day (ecliptic J2000).';

COMMENT ON COLUMN kf_state.v_obs_z IS
'Heliocentric observer velocity z at epoch, AU/day (ecliptic J2000).';

COMMENT ON COLUMN kf_state.universal_anomaly IS
'Last universal anomaly of the two-body propagation (warm start of the next solve); NULL '
'before the first propagation.';

COMMENT ON COLUMN kf_state.nis_ema IS
'Exponential moving average of the normalized innovation squared, driving the fading-memory '
'inflation; NULL before the first update.';

COMMENT ON COLUMN kf_state.dynamic_family IS
'Dynamical family of the two-body orbit implied by the state (e.g. MBA, NEO, Jupiter trojan, '
'Centaur, TNO; Unknown when the state does not convert to a bound orbit).';

COMMENT ON COLUMN kf_state.semi_major_axis IS
'Semi-major axis of that orbit, AU (0 when Unknown).';

COMMENT ON COLUMN kf_state.eccentricity IS
'Eccentricity of that orbit (0 when Unknown).';
