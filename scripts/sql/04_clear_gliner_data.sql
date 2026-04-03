-- =============================================================================
-- 04_clear_gliner_data.sql
-- Truncate only gliner_samples. Fast reset during GLiNER iteration.
-- Run with: psql $DATABASE_URL -f scripts/sql/04_clear_gliner_data.sql
--       or: python scripts/init_db.py --clear-gliner
-- =============================================================================

TRUNCATE gliner_samples RESTART IDENTITY CASCADE;
