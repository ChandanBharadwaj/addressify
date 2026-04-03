"""SQLAlchemy ORM models for the address extraction system.

Tables:
  gliner_samples   — GLiNER fine-tuning data
  dataset_versions — Versioned snapshots of training data
  model_versions   — Model registry
  training_runs    — One row per training job
  epoch_metrics    — Per-epoch metrics written during training
  evaluation_runs  — One row per deliberate eval job
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DataSplit(str, enum.Enum):
    train = "train"
    val = "val"
    test = "test"


class DataSource(str, enum.Enum):
    synthetic = "synthetic"
    manual = "manual"
    augmented = "augmented"


class RunStatus(str, enum.Enum):
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


# ---------------------------------------------------------------------------
# GLiNER training data
# ---------------------------------------------------------------------------

class GlinerSample(Base):
    """One annotated training example for GLiNER fine-tuning."""
    __tablename__ = "gliner_samples"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    raw_text = Column(Text, nullable=False)
    tokenized_text = Column(ARRAY(Text), nullable=False)
    ner = Column(JSONB, nullable=False, server_default="'[]'::jsonb")
    split = Column(Enum(DataSplit, name="data_split", create_type=False), nullable=False)
    source = Column(Enum(DataSource, name="data_source", create_type=False), nullable=False)
    locale = Column(String(10))
    country_code = Column(String(2))
    language_code = Column(String(2))
    lineage = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------------------
# Dataset versioning
# ---------------------------------------------------------------------------

class DatasetVersion(Base):
    """Snapshot of a training dataset used for a training run."""
    __tablename__ = "dataset_versions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(Text, nullable=False, unique=True)
    description = Column(Text)
    split_counts = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    locale_counts = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    source_counts = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    filter_criteria = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    created_by = Column(Text)

    training_runs = relationship("TrainingRun", back_populates="dataset_version")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class ModelVersion(Base):
    """Registry entry for a trained model artifact."""
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_name", "version_tag", name="uq_model_version"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_name = Column(Text, nullable=False)
    version_tag = Column(Text, nullable=False)
    base_model = Column(Text, nullable=False)
    description = Column(Text)
    is_production = Column(Boolean, nullable=False, server_default="false")
    artifact_path = Column(Text)
    artifact_hash = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    created_by = Column(Text)

    training_runs = relationship("TrainingRun", back_populates="model_version")
    evaluation_runs = relationship("EvaluationRun", back_populates="model_version")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TrainingRun(Base):
    """One training job."""
    __tablename__ = "training_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id = Column(UUID(as_uuid=True), ForeignKey("model_versions.id"), nullable=False)
    dataset_version_id = Column(UUID(as_uuid=True), ForeignKey("dataset_versions.id"))
    status = Column(Enum(RunStatus, name="run_status", create_type=False),
                    nullable=False, server_default="running")
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    ended_at = Column(DateTime(timezone=True))
    hyperparameters = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    hardware = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    git_commit = Column(String(40))
    final_metrics = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    notes = Column(Text)
    created_by = Column(Text)

    model_version = relationship("ModelVersion", back_populates="training_runs")
    dataset_version = relationship("DatasetVersion", back_populates="training_runs")
    epoch_metrics = relationship("EpochMetric", back_populates="training_run",
                                 cascade="all, delete-orphan")


class EpochMetric(Base):
    """Per-epoch training metrics."""
    __tablename__ = "epoch_metrics"
    __table_args__ = (
        UniqueConstraint("training_run_id", "epoch", name="uq_epoch_run_epoch"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    training_run_id = Column(UUID(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"),
                             nullable=False)
    epoch = Column(SmallInteger, nullable=False)
    train_loss = Column(Float)
    val_loss = Column(Float)
    entity_f1 = Column(Float)
    component_accuracy = Column(Float)
    per_label_metrics = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    epoch_duration_seconds = Column(Integer)
    learning_rate = Column(Float)
    recorded_at = Column(DateTime(timezone=True), server_default=func.now())

    training_run = relationship("TrainingRun", back_populates="epoch_metrics")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class EvaluationRun(Base):
    """One evaluation job with aggregated metrics."""
    __tablename__ = "evaluation_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id = Column(UUID(as_uuid=True), ForeignKey("model_versions.id"), nullable=False)
    training_run_id = Column(UUID(as_uuid=True), ForeignKey("training_runs.id"))
    dataset_version_id = Column(UUID(as_uuid=True), ForeignKey("dataset_versions.id"))
    split = Column(Enum(DataSplit, name="data_split", create_type=False), nullable=False)
    locale_filter = Column(Text)
    country_filter = Column(String(2))
    status = Column(Enum(RunStatus, name="run_status", create_type=False),
                    nullable=False, server_default="running")
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    ended_at = Column(DateTime(timezone=True))
    entity_f1 = Column(Float)
    component_accuracy = Column(Float)
    metrics = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    latency_p50_ms = Column(Float)
    latency_p95_ms = Column(Float)
    latency_p99_ms = Column(Float)
    latency_mean_ms = Column(Float)
    throughput_samples_per_sec = Column(Float)
    peak_memory_mb = Column(Integer)
    num_samples = Column(Integer)
    config = Column(JSONB, nullable=False, server_default="'{}'::jsonb")
    notes = Column(Text)

    model_version = relationship("ModelVersion", back_populates="evaluation_runs")
