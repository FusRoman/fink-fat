-- squawk-ignore-file adding-required-field
-- `survey` is required on purpose: failing on a non-empty table is how V2
-- refuses pre-V2 observations (see below).

-- V2 — `observations.survey`, and the real meaning of `object_id`.
--
-- FROZEN once released, like every applied migration (refinery checksum):
-- write `V3__<description>.sql` for any further change.
--
-- Each alert now carries both of its identifiers, under survey-neutral
-- columns:
--
-- | Column      | ZTF      | LSST          | Role                                   |
-- |-------------|----------|---------------|----------------------------------------|
-- | `id`        | candid   | diaSourceId   | the source: fink-fat's processing key  |
-- | `object_id` | objectId | diaObjectId   | the object: Fink's index, bridge only  |
-- | `survey`    | ZTF      | LSST          | the alert's provenance                 |
--
-- Before V2, LSST rows stored the diaSourceId in `object_id` too, which is
-- not a key Fink can be queried with. Such rows cannot be repaired (Fink has
-- no lookup by diaSourceId), so V2 requires an EMPTY `observations` table:
-- `NOT NULL` without a default fails on any existing row, on purpose. A
-- database holding pre-V2 observations must be recreated.

-- Lock/statement limits (SET LOCAL: they hold until the end of refinery's
-- migration transaction), as in V1. lock_timeout: fail after 1 min instead of
-- queueing behind a long explorer query, which would also block every query
-- queued behind this one. statement_timeout: adding a column to the empty
-- table this migration requires is a catalogue change, instantaneous.
SET LOCAL lock_timeout = '1min';
SET LOCAL statement_timeout = '1min';

ALTER TABLE observations
ADD COLUMN survey TEXT NOT NULL
CONSTRAINT observations_survey_check CHECK (survey IN ('ZTF', 'LSST'));

COMMENT ON COLUMN observations.id IS
'Source identifier: ZTF candid or LSST diaSourceId. fink-fat''s processing key: primary key, '
'referenced by branch_observations.obs_id.';

COMMENT ON COLUMN observations.object_id IS
'Object identifier Fink indexes its alerts by: ZTF objectId or LSST diaObjectId (as text). '
'The bridge to Fink only (portal links, cutouts, reverse search), never a processing key.';

COMMENT ON COLUMN observations.survey IS
'Survey of the alert: ZTF or LSST. Set by the writer: the streaming pipeline from its '
'configuration, fink-fat convert from mpc_code_obs.';
