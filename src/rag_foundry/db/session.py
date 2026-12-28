"""Database engine, session factory, and health check utilities."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from rag_foundry.db.models import Document, DocumentChunk


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL."""
    return create_engine(database_url, pool_pre_ping=True, future=True)


def create_session_factory(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Create an engine and matching sessionmaker."""
    engine = create_db_engine(database_url)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, factory


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_health(factory: sessionmaker[Session]) -> dict[str, Any]:
    """Check database connectivity, schema readiness, and corpus counts."""
    try:
        with factory() as session:
            session.execute(text("SELECT 1"))
            inspector = inspect(session.bind)
            tables = set(inspector.get_table_names())
            schema_ready = {"documents", "document_chunks", "query_traces", "eval_runs"}.issubset(
                tables
            )
            doc_count = 0
            chunk_count = 0
            if schema_ready:
                doc_count = int(session.scalar(select(func.count()).select_from(Document)) or 0)
                chunk_count = int(
                    session.scalar(select(func.count()).select_from(DocumentChunk)) or 0
                )
            return {
                "database_connected": True,
                "schema_ready": schema_ready,
                "document_count": doc_count,
                "chunk_count": chunk_count,
            }
    except SQLAlchemyError as exc:
        return {
            "database_connected": False,
            "schema_ready": False,
            "document_count": 0,
            "chunk_count": 0,
            "error": str(exc).splitlines()[0],
        }
