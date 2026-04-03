-- =============================================================================
-- 01_schema_init.sql
-- Full schema creation — idempotent (safe to run multiple times).
-- Run with: psql $DATABASE_URL -f scripts/sql/01_schema_init.sql
--       or: python scripts/init_db.py
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Extensions
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------------------
-- Enum types
-- ---------------------------------------------------------------------------
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'data_split') THEN
        CREATE TYPE data_split AS ENUM ('train', 'val', 'test');
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'data_source') THEN
        CREATE TYPE data_source AS ENUM ('synthetic', 'manual', 'augmented');
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'run_status') THEN
        CREATE TYPE run_status AS ENUM ('running', 'completed', 'failed', 'cancelled');
    END IF;
END $$;

-- ---------------------------------------------------------------------------
-- gliner_samples  — GLiNER fine-tuning data
-- tokenized_text: whitespace-split word tokens
-- ner: [[start_idx, end_idx, "label"], ...] (inclusive, 0-based into tokenized_text)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gliner_samples (
    id               UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    raw_text         TEXT        NOT NULL,
    tokenized_text   TEXT[]      NOT NULL,
    ner              JSONB       NOT NULL DEFAULT '[]',
    split            data_split  NOT NULL,
    source           data_source NOT NULL,
    locale           VARCHAR(10),
    country_code     CHAR(2),
    language_code    CHAR(2),
    lineage          JSONB       NOT NULL DEFAULT '{}',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_gliner_split   ON gliner_samples (split);
CREATE INDEX IF NOT EXISTS idx_gliner_country ON gliner_samples (country_code);
CREATE INDEX IF NOT EXISTS idx_gliner_source  ON gliner_samples (source);
CREATE INDEX IF NOT EXISTS idx_gliner_ner     ON gliner_samples USING GIN (ner);

-- ---------------------------------------------------------------------------
-- dataset_versions  — versioned snapshots of training data
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dataset_versions (
    id              UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            TEXT        NOT NULL UNIQUE,
    description     TEXT,
    split_counts    JSONB       NOT NULL DEFAULT '{}',
    locale_counts   JSONB       NOT NULL DEFAULT '{}',
    source_counts   JSONB       NOT NULL DEFAULT '{}',
    filter_criteria JSONB       NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT now(),
    created_by      TEXT
);

-- ---------------------------------------------------------------------------
-- model_versions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_versions (
    id            UUID       PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name    TEXT       NOT NULL,
    version_tag   TEXT       NOT NULL,
    base_model    TEXT       NOT NULL,
    description   TEXT,
    is_production BOOLEAN    NOT NULL DEFAULT false,
    artifact_path TEXT,
    artifact_hash TEXT,
    created_at    TIMESTAMPTZ DEFAULT now(),
    created_by    TEXT,
    CONSTRAINT uq_model_version UNIQUE (model_name, version_tag)
);

CREATE INDEX IF NOT EXISTS idx_model_is_production ON model_versions (is_production);

-- ---------------------------------------------------------------------------
-- training_runs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS training_runs (
    id                 UUID       PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id   UUID       NOT NULL REFERENCES model_versions (id),
    dataset_version_id UUID       REFERENCES dataset_versions (id),
    status             run_status NOT NULL DEFAULT 'running',
    started_at         TIMESTAMPTZ DEFAULT now(),
    ended_at           TIMESTAMPTZ,
    hyperparameters    JSONB      NOT NULL DEFAULT '{}',
    hardware           JSONB      NOT NULL DEFAULT '{}',
    git_commit         CHAR(40),
    final_metrics      JSONB      NOT NULL DEFAULT '{}',
    notes              TEXT,
    created_by         TEXT
);

CREATE INDEX IF NOT EXISTS idx_training_runs_model   ON training_runs (model_version_id);
CREATE INDEX IF NOT EXISTS idx_training_runs_status  ON training_runs (status);
CREATE INDEX IF NOT EXISTS idx_training_runs_started ON training_runs (started_at);

-- ---------------------------------------------------------------------------
-- epoch_metrics
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS epoch_metrics (
    id                     UUID      PRIMARY KEY DEFAULT uuid_generate_v4(),
    training_run_id        UUID      NOT NULL REFERENCES training_runs (id) ON DELETE CASCADE,
    epoch                  SMALLINT  NOT NULL,
    train_loss             FLOAT,
    val_loss               FLOAT,
    entity_f1              FLOAT,
    component_accuracy     FLOAT,
    per_label_metrics      JSONB     NOT NULL DEFAULT '{}',
    epoch_duration_seconds INTEGER,
    learning_rate          FLOAT,
    recorded_at            TIMESTAMPTZ DEFAULT now(),
    CONSTRAINT uq_epoch_run_epoch UNIQUE (training_run_id, epoch)
);

CREATE INDEX IF NOT EXISTS idx_epoch_metrics_run ON epoch_metrics (training_run_id);

-- ---------------------------------------------------------------------------
-- evaluation_runs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id                         UUID       PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id           UUID       NOT NULL REFERENCES model_versions (id),
    training_run_id            UUID       REFERENCES training_runs (id),
    dataset_version_id         UUID       REFERENCES dataset_versions (id),
    split                      data_split NOT NULL,
    locale_filter              TEXT,
    country_filter             CHAR(2),
    status                     run_status NOT NULL DEFAULT 'running',
    started_at                 TIMESTAMPTZ DEFAULT now(),
    ended_at                   TIMESTAMPTZ,
    entity_f1                  FLOAT,
    component_accuracy         FLOAT,
    metrics                    JSONB      NOT NULL DEFAULT '{}',
    latency_p50_ms             FLOAT,
    latency_p95_ms             FLOAT,
    latency_p99_ms             FLOAT,
    latency_mean_ms            FLOAT,
    throughput_samples_per_sec FLOAT,
    peak_memory_mb             INTEGER,
    num_samples                INTEGER,
    config                     JSONB      NOT NULL DEFAULT '{}',
    notes                      TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_entity_f1   ON evaluation_runs (entity_f1);
CREATE INDEX IF NOT EXISTS idx_eval_model_split ON evaluation_runs (model_version_id, split);
CREATE INDEX IF NOT EXISTS idx_eval_status      ON evaluation_runs (status);
CREATE INDEX IF NOT EXISTS idx_eval_started     ON evaluation_runs (started_at);

-- ---------------------------------------------------------------------------
-- Analytical views
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW model_leaderboard AS
SELECT
    mv.model_name, mv.version_tag, mv.is_production,
    er.entity_f1, er.component_accuracy, er.latency_p95_ms,
    er.num_samples, er.started_at AS evaluated_at
FROM evaluation_runs er
JOIN model_versions mv ON er.model_version_id = mv.id
WHERE er.split = 'test'
  AND er.status = 'completed'
  AND er.started_at = (
      SELECT MAX(er2.started_at)
      FROM evaluation_runs er2
      WHERE er2.model_version_id = er.model_version_id
        AND er2.split = 'test'
        AND er2.status = 'completed'
  )
ORDER BY er.entity_f1 DESC NULLS LAST;

CREATE OR REPLACE VIEW version_regression_check AS
SELECT
    mv.version_tag,
    curr.entity_f1              AS current_f1,
    prev.entity_f1              AS previous_f1,
    curr.entity_f1 - prev.entity_f1 AS f1_delta,
    curr.latency_p95_ms         AS current_p95_ms,
    prev.latency_p95_ms         AS previous_p95_ms
FROM evaluation_runs curr
JOIN evaluation_runs prev
    ON curr.model_version_id = prev.model_version_id
    AND prev.started_at = (
        SELECT MAX(er3.started_at)
        FROM evaluation_runs er3
        WHERE er3.model_version_id = curr.model_version_id
          AND er3.split = curr.split
          AND er3.status = 'completed'
          AND er3.id != curr.id
    )
JOIN model_versions mv ON curr.model_version_id = mv.id
WHERE curr.split = 'val'
  AND curr.status = 'completed';
