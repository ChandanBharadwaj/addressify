#!/usr/bin/env python3
"""Load GLiNER training data into gliner_samples table.

Reads a JSONL file where each line is:
  {"raw_text": "...", "tokenized_text": [...], "ner": [[start, end, "label"], ...],
   "split": "train", "source": "synthetic", "locale": "en_US",
   "country_code": "US", "language_code": "en", "lineage": {}}

Usage:
    # Load the bundled sample data (default)
    python scripts/prepare_gliner_data.py

    # Load a custom JSONL file
    python scripts/prepare_gliner_data.py --file path/to/annotations.jsonl

    # Clear existing data then reload
    python scripts/prepare_gliner_data.py --clear
    python scripts/prepare_gliner_data.py --clear --file path/to/annotations.jsonl
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sqlalchemy import text

from address_extractor.data.gliner_loader import load_jsonl
from address_extractor.db.schema_init import create_gliner_table, drop_gliner_table
from address_extractor.db.session import get_session

DEFAULT_SAMPLE_PATH = "data/sample_training_data.jsonl"


def insert_samples(session, samples: list[dict], batch_size: int = 500) -> int:
    """Insert samples into gliner_samples table. Returns count inserted."""
    inserted = 0
    for i in range(0, len(samples), batch_size):
        batch = samples[i: i + batch_size]
        for s in batch:
            session.execute(
                text("""
                    INSERT INTO gliner_samples
                        (id, raw_text, tokenized_text, ner, split, source,
                         locale, country_code, language_code, lineage)
                    VALUES
                        (:id, :raw_text, :tokenized_text, CAST(:ner AS jsonb), :split, :source,
                         :locale, :cc, :lang, CAST(:lineage AS jsonb))
                """),
                {
                    "id": str(uuid.uuid4()),
                    "raw_text": s["raw_text"],
                    "tokenized_text": s["tokenized_text"],
                    "ner": json.dumps(s["ner"]),
                    "split": s.get("split", "train"),
                    "source": s.get("source", "synthetic"),
                    "locale": s.get("locale", ""),
                    "cc": s.get("country_code", ""),
                    "lang": s.get("language_code", ""),
                    "lineage": json.dumps(s.get("lineage", {})),
                },
            )
        session.flush()
        inserted += len(batch)
        print(f"  Inserted {inserted}/{len(samples)} samples")
    return inserted


def main():
    parser = argparse.ArgumentParser(description="Load GLiNER training data into DB")
    parser.add_argument(
        "--file", default=DEFAULT_SAMPLE_PATH,
        help=f"Path to JSONL file to import (default: {DEFAULT_SAMPLE_PATH})",
    )
    parser.add_argument(
        "--clear", action="store_true",
        help="Drop and recreate gliner_samples table before loading",
    )
    args = parser.parse_args()

    create_gliner_table()

    if args.clear:
        drop_gliner_table()
        create_gliner_table()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        sys.exit(1)

    print(f"\nLoading from {file_path}...")
    samples = load_jsonl(str(file_path))
    print(f"  {len(samples)} records parsed")

    with get_session() as session:
        n = insert_samples(session, samples)

    print(f"\nTotal inserted: {n}")
    print("Verify with: SELECT split, count(*) FROM gliner_samples GROUP BY split;")


if __name__ == "__main__":
    main()
