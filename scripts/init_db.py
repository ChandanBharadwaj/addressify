"""
Database initialisation / reset utility.

Usage
-----
  python scripts/init_db.py                    # create schema (idempotent)
  python scripts/init_db.py --drop             # drop everything
  python scripts/init_db.py --drop --init      # full reset
  python scripts/init_db.py --clear-training   # truncate all training tables
  python scripts/init_db.py --clear-gliner     # truncate gliner_samples only

Requires DATABASE_URL environment variable:
  export DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

SQL_DIR = Path(__file__).parent / "sql"


def _get_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit(
            "ERROR: DATABASE_URL is not set.\n"
            "Example: export DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor"
        )
    return url


def _run_sql_file(engine, filename: str) -> None:
    sql = (SQL_DIR / filename).read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql))
    print(f"  ok: {filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Database init / reset tool")
    parser.add_argument("--drop", action="store_true", help="Drop all tables and types")
    parser.add_argument("--init", action="store_true", help="Create schema (default if no flags given)")
    parser.add_argument("--clear-training", action="store_true", help="Truncate all training data")
    parser.add_argument("--clear-gliner", action="store_true", help="Truncate gliner_samples only")
    args = parser.parse_args()

    # Default: create schema when no flags given
    if not any([args.drop, args.init, args.clear_training, args.clear_gliner]):
        args.init = True

    engine = create_engine(_get_url(), future=True)

    if args.drop:
        print("Dropping schema...")
        _run_sql_file(engine, "02_schema_drop.sql")

    if args.init:
        print("Creating schema...")
        _run_sql_file(engine, "01_schema_init.sql")

    if args.clear_training:
        print("Clearing all training data...")
        _run_sql_file(engine, "03_clear_training_data.sql")

    if args.clear_gliner:
        print("Clearing gliner_samples...")
        _run_sql_file(engine, "04_clear_gliner_data.sql")

    print("Done.")


if __name__ == "__main__":
    main()
