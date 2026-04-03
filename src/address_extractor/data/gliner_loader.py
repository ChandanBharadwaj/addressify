"""Load GLiNER training samples from a JSONL file.

Each line must be a JSON object with at least:
    {"tokenized_text": [...], "ner": [[start, end, "label"], ...]}

Optional fields: raw_text, split, source, locale, country_code, language_code, lineage
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load GLiNER training samples from a JSONL file."""
    samples: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "tokenized_text" not in obj or "ner" not in obj:
                raise ValueError(f"Line {line_num}: missing 'tokenized_text' or 'ner'")
            obj.setdefault("raw_text", " ".join(obj["tokenized_text"]))
            obj.setdefault("split", "train")
            obj.setdefault("source", "manual")
            obj.setdefault("locale", "")
            obj.setdefault("country_code", "")
            obj.setdefault("language_code", "")
            obj.setdefault("lineage", {"source_file": str(path)})
            samples.append(obj)
    return samples
