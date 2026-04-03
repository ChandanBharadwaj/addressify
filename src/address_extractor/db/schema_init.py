"""Initialize the gliner_samples table (no Alembic required).

Usage:
    DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor \
    python -m address_extractor.db.schema_init
"""
from __future__ import annotations

from sqlalchemy import text

from address_extractor.db.session import get_engine

GLINER_SAMPLES_DDL = """
-- GLiNER training / evaluation data
-- Each row is one annotated text with entity spans and labels.
-- Format matches GLiNER's expected input:
--   tokenized_text: TEXT[]   (whitespace-split words)
--   ner:            JSONB    ([[start_idx, end_idx, "label"], ...])
--                              indices are inclusive, 0-based into tokenized_text

CREATE TABLE IF NOT EXISTS gliner_samples (
    id               UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    raw_text         TEXT        NOT NULL,
    tokenized_text   TEXT[]      NOT NULL,
    ner              JSONB       NOT NULL DEFAULT '[]',

    -- Metadata
    split            data_split  NOT NULL,          -- train / val / test
    source           data_source NOT NULL,          -- synthetic / manual / augmented
    locale           VARCHAR(10),
    country_code     CHAR(2),
    language_code    CHAR(2),
    lineage          JSONB       NOT NULL DEFAULT '{}',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_gliner_split       ON gliner_samples (split);
CREATE INDEX IF NOT EXISTS idx_gliner_country     ON gliner_samples (country_code);
CREATE INDEX IF NOT EXISTS idx_gliner_source      ON gliner_samples (source);
CREATE INDEX IF NOT EXISTS idx_gliner_ner         ON gliner_samples USING GIN (ner);
"""

DROP_DDL = """
DROP TABLE IF EXISTS gliner_samples CASCADE;
"""


def create_gliner_table(engine=None):
    """Create the gliner_samples table (idempotent)."""
    _engine = engine or get_engine()
    with _engine.begin() as conn:
        conn.execute(text(GLINER_SAMPLES_DDL))
    print("gliner_samples table ready.")


def drop_gliner_table(engine=None):
    """Drop the gliner_samples table."""
    _engine = engine or get_engine()
    with _engine.begin() as conn:
        conn.execute(text(DROP_DDL))
    print("gliner_samples table dropped.")


if __name__ == "__main__":
    create_gliner_table()
