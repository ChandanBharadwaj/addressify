-- =============================================================================
-- 02_schema_drop.sql
-- Drop everything in dependency order.
-- WARNING: This deletes all data. Use with care.
-- Run with: psql $DATABASE_URL -f scripts/sql/02_schema_drop.sql
--       or: python scripts/init_db.py --drop
-- =============================================================================

DROP VIEW IF EXISTS version_regression_check;
DROP VIEW IF EXISTS model_leaderboard;

DROP TABLE IF EXISTS epoch_metrics CASCADE;
DROP TABLE IF EXISTS evaluation_runs CASCADE;
DROP TABLE IF EXISTS training_runs CASCADE;
DROP TABLE IF EXISTS model_versions CASCADE;
DROP TABLE IF EXISTS dataset_versions CASCADE;
DROP TABLE IF EXISTS gliner_samples CASCADE;

DROP TYPE IF EXISTS run_status CASCADE;
DROP TYPE IF EXISTS data_source CASCADE;
DROP TYPE IF EXISTS data_split CASCADE;
