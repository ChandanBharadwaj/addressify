"""YAML configuration loader backed by pydantic."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class GLiNERConfig(BaseModel):
    model_name: str = "urchade/gliner_multi_pii-v1"
    checkpoint_path: str | None = None
    span_threshold: float = 0.15
    component_threshold: float = 0.05
    max_words_per_chunk: int = 300
    overlap_words: int = 50


class DataConfig(BaseModel):
    sample_data_path: str = "data/sample_training_data.jsonl"


class SystemConfig(BaseModel):
    gliner: GLiNERConfig = Field(default_factory=GLiNERConfig)
    data: DataConfig = Field(default_factory=DataConfig)


def load_config(path: str | Path = "configs/default.yaml") -> SystemConfig:
    """Load system config from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        return SystemConfig()
    with config_path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return SystemConfig.model_validate(raw)
