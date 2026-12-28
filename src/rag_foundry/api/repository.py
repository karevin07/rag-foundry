"""Repository layer abstracting PostgreSQL persistence for the FastAPI service."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, sessionmaker

from rag_foundry.config import Settings
from rag_foundry.db.models import Document, EvalRun, QueryTrace
from rag_foundry.db.session import check_db_health, session_scope
from rag_foundry.graph.workflow import persist_query_trace
from rag_foundry.ingestion.parser import ParsedDocument
from rag_foundry.ingestion.pipeline import ingest_documents


class AppRepository(Protocol):
    """Storage interface used by FastAPI route handlers."""

    def health(self) -> dict[str, Any]: ...
    def list_documents(
        self, *, category: str | None = None, acl_tag: str | None = None
    ) -> list[dict[str, Any]]: ...
    def ingest(self, documents: list[ParsedDocument]) -> dict[str, Any]: ...
    def save_trace(self, result: dict[str, Any]) -> None: ...
    def get_conversation_history(
        self, conversation_id: str, *, limit: int = 5
    ) -> list[dict[str, str]]: ...
    def list_traces(self, *, limit: int = 20) -> list[dict[str, Any]]: ...
    def latest_eval(self) -> tuple[str | None, list[dict[str, Any]]]: ...


class PostgresRepository:
    """Production repository backed by PostgreSQL + pgvector."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker[Session],
        embeddings: Embeddings,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._embeddings = embeddings

    def health(self) -> dict[str, Any]:
        return check_db_health(self._session_factory)

    def list_documents(
        self, *, category: str | None = None, acl_tag: str | None = None
    ) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(Document).order_by(Document.doc_id.asc())
            if category:
                stmt = stmt.where(Document.category == category.strip().lower())
            if acl_tag:
                stmt = stmt.where(Document.acl_tags.any(acl_tag.strip().lower()))
            rows = session.scalars(stmt).all()
            return [
                {
                    "doc_id": row.doc_id,
                    "title": row.title,
                    "source_path": row.source_path,
                    "category": row.category,
                    "acl_tags": list(row.acl_tags or []),
                    "content_hash": row.content_hash,
                    "version": row.version,
                    "chunk_count": row.chunk_count,
                    "metadata": dict(row.doc_metadata or {}),
                    "updated_at": row.updated_at,
                }
                for row in rows
            ]

    def ingest(self, documents: list[ParsedDocument]) -> dict[str, Any]:
        with session_scope(self._session_factory) as session:
            summary = ingest_documents(
                session=session,
                documents=documents,
                embeddings=self._embeddings,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            return summary.to_dict()

    def save_trace(self, result: dict[str, Any]) -> None:
        with session_scope(self._session_factory) as session:
            persist_query_trace(session, result)

    def get_conversation_history(
        self, conversation_id: str, *, limit: int = 5
    ) -> list[dict[str, str]]:
        if not conversation_id:
            return []
        with self._session_factory() as session:
            rows = session.scalars(
                select(QueryTrace)
                .where(QueryTrace.conversation_id == conversation_id)
                .order_by(desc(QueryTrace.created_at))
                .limit(limit)
            ).all()
            history: list[dict[str, str]] = []
            for row in reversed(rows):
                history.append({"role": "user", "content": row.query_text})
                history.append({"role": "assistant", "content": row.answer})
            return history

    def list_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(QueryTrace).order_by(desc(QueryTrace.created_at)).limit(limit)
            ).all()
            return [
                {
                    "trace_id": row.id,
                    "conversation_id": row.conversation_id,
                    "query": row.query_text,
                    "standalone_query": row.standalone_query,
                    "rewritten_query": row.rewritten_query,
                    "retrieval_mode": row.retrieval_mode,
                    "rerank_enabled": bool(row.rerank_enabled),
                    "category_filter": row.category_filter,
                    "acl_tags": list(row.acl_tags or []),
                    "abstained": row.abstained,
                    "citation_validity": row.citation_validity,
                    "node_path": list(row.node_path or []),
                    "step_latencies_ms": dict(row.step_latencies_ms or {}),
                    "total_latency_ms": row.total_latency_ms,
                    "retry_count": row.retry_count,
                    "total_tokens": row.total_tokens,
                    "estimated_cost_usd": row.estimated_cost_usd,
                    "llm_provider": row.llm_provider,
                    "embedding_provider": row.embedding_provider,
                    "created_at": row.created_at,
                }
                for row in rows
            ]

    def latest_eval(self) -> tuple[str | None, list[dict[str, Any]]]:
        with self._session_factory() as session:
            latest_group = session.scalar(
                select(EvalRun.run_group_id).order_by(desc(EvalRun.created_at)).limit(1)
            )
            if not latest_group:
                return None, []
            rows = session.scalars(
                select(EvalRun)
                .where(EvalRun.run_group_id == latest_group)
                .order_by(EvalRun.created_at.asc())
            ).all()
            items = [
                {
                    "id": row.id,
                    "run_group_id": row.run_group_id,
                    "mode": row.mode,
                    "rerank_enabled": bool(row.rerank_enabled),
                    "dataset_path": row.dataset_path,
                    "dataset_size": row.dataset_size,
                    "top_k": row.top_k,
                    "llm_provider": row.llm_provider,
                    "embedding_provider": row.embedding_provider,
                    "hit_at_k": row.hit_at_k,
                    "recall_at_k": row.recall_at_k,
                    "mrr": row.mrr,
                    "citation_validity": row.citation_validity,
                    "fact_recall": float(row.fact_recall or 0.0),
                    "abstention_accuracy": row.abstention_accuracy,
                    "p50_latency_ms": row.p50_latency_ms,
                    "p95_latency_ms": row.p95_latency_ms,
                    "created_at": row.created_at,
                }
                for row in rows
            ]
            return latest_group, items
