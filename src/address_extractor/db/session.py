"""Database engine and session factory."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from address_extractor.db.models import Base


def _get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL environment variable not set. "
            "Example: postgresql://postgres:postgres@localhost:5433/address_extractor"
        )
    return url


def create_db_engine(database_url: str | None = None, **kwargs):
    url = database_url or _get_database_url()
    defaults = {"pool_size": 5, "max_overflow": 10, "pool_pre_ping": True, "echo": False}
    defaults.update(kwargs)
    return create_engine(url, **defaults)


_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_db_engine()
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _SessionLocal


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Yield a database session, committing on success and rolling back on error."""
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
