-- =============================================================================
-- 03_clear_training_data.sql
-- Truncate all training data. Schema is preserved.
-- Run with: psql $DATABASE_URL -f scripts/sql/03_clear_training_data.sql
--       or: python scripts/init_db.py --clear-training
-- =============================================================================

TRUNCATE gliner_samples RESTART IDENTITY CASCADE;
