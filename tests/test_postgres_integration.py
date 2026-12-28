"""PostgreSQL + pgvector integration tests (enabled when TEST_DATABASE_URL is set)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from rag_foundry.api.app import create_app
from rag_foundry.api.repository import PostgresRepository
from rag_foundry.config import Settings
from rag_foundry.db.models import Document, DocumentChunk, EvalRun, QueryTrace
from rag_foundry.db.session import create_session_factory, session_scope
from rag_foundry.eval.runner import run_comparison
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.ingestion.parser import parse_markdown_document
from rag_foundry.ingestion.pipeline import ingest_documents, ingest_path
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings
from rag_foundry.providers.llm import GroundedMockChatModel
from rag_foundry.retrieval.hybrid import PgVectorHybridRetriever
from rag_foundry.retrieval.reranker import HeuristicReranker

TEST_DB_URL = os.getenv("TEST_DATABASE_URL", "")
REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not TEST_DB_URL,
    reason="TEST_DATABASE_URL not set; skipping live pgvector integration tests.",
)


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


def test_postgres_phase2_migration_multiturn_sse_and_eval() -> None:
    engine, session_factory = create_session_factory(TEST_DB_URL)
    embeddings = DeterministicHashEmbeddings(dim=384)
    settings = Settings(
        database_url=TEST_DB_URL,
        llm_provider="mock",
        embedding_provider="mock",
        reranker_provider="heuristic",
    )

    try:
        with session_factory() as session:
            indexes = {
                row[0]
                for row in session.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE tablename IN ('documents', 'document_chunks', 'query_traces')"
                    )
                ).fetchall()
            }
            trace_cols = {
                row[0]
                for row in session.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'query_traces'"
                    )
                ).fetchall()
            }
            eval_cols = {
                row[0]
                for row in session.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'eval_runs'"
                    )
                ).fetchall()
            }

        assert "ix_document_chunks_embedding_hnsw" in indexes
        assert "ix_document_chunks_tsv_gin" in indexes
        assert "ix_document_chunks_acl_tags_gin" in indexes
        assert "ix_query_traces_conv_created_desc" in indexes
        assert {"conversation_id", "standalone_query", "rerank_enabled"}.issubset(trace_cols)
        assert {"rerank_enabled", "fact_recall"}.issubset(eval_cols)

        with session_scope(session_factory) as session:
            first = ingest_path(session, REPO_ROOT / "data" / "sample_docs", embeddings)
            chunk_count_after_first = int(
                session.scalar(select(func.count()).select_from(DocumentChunk)) or 0
            )
        assert first.inserted == 13
        assert chunk_count_after_first > 0

        with session_scope(session_factory) as session:
            second = ingest_path(session, REPO_ROOT / "data" / "sample_docs", embeddings)
            chunk_count_after_second = int(
                session.scalar(select(func.count()).select_from(DocumentChunk)) or 0
            )
        assert second.inserted == 0
        assert second.updated == 0
        assert second.unchanged == 13
        assert second.total_chunks_written == 0
        assert chunk_count_after_second == chunk_count_after_first

        # Verify version bump & atomic chunk replacement on content mutation.
        updated_doc = parse_markdown_document(
            "# Mutated Doc\n\nInitial version text.",
            source_path="mutated_test.md",
            override_doc_id="tmp-mutation-check",
            override_acl_tags=["public"],
        )
        updated_doc_v2 = parse_markdown_document(
            "# Mutated Doc\n\nUpdated version text with new facts.",
            source_path="mutated_test.md",
            override_doc_id="tmp-mutation-check",
            override_acl_tags=["public"],
        )
        with session_scope(session_factory) as session:
            r1 = ingest_documents(session, [updated_doc], embeddings)
            r2 = ingest_documents(session, [updated_doc_v2], embeddings)
            row = session.get(Document, "tmp-mutation-check")
            assert r1.inserted == 1
            assert r2.updated == 1
            assert row is not None and row.version == 2
            session.delete(row)

        retriever = PgVectorHybridRetriever(session_factory=session_factory, embeddings=embeddings)
        pipeline = RAGPipeline(
            settings=settings,
            retriever=retriever,
            chat_model=GroundedMockChatModel(),
            reranker=HeuristicReranker(),
        )
        repo = PostgresRepository(
            settings=settings,
            session_factory=session_factory,
            embeddings=embeddings,
        )
        client = TestClient(create_app(settings=settings, pipeline=pipeline, repository=repo))

        # Single-turn factual query (verify rerank + no Section: leakage).
        turn1 = client.post(
            "/api/v1/query",
            json={
                "conversation_id": "pg-conv-01",
                "query": "Summarize the Nimbus Bronze layer storage specifications.",
                "mode": "hybrid_rrf",
                "acl_tags": ["public"],
                "enable_rerank": True,
            },
        )
        assert turn1.status_code == 200
        assert "X-Request-ID" in turn1.headers
        assert turn1.json()["rerank_enabled"] is True
        assert "Section:" not in turn1.json()["answer"]

        # Multi-turn follow-up relies solely on PostgreSQL query_traces history.
        turn2 = client.post(
            "/api/v1/query",
            json={
                "conversation_id": "pg-conv-01",
                "query": "What about its retention window?",
                "mode": "hybrid_rrf",
                "acl_tags": ["public"],
                "enable_rerank": True,
            },
        )
        assert turn2.status_code == 200
        t2 = turn2.json()
        assert "bronze" in t2["standalone_query"].lower()
        assert t2["abstained"] is False
        assert "90 days" in t2["answer"].lower()

        # SSE streaming endpoint persists trace to PostgreSQL.
        sse_resp = client.post(
            "/api/v1/query/stream",
            json={
                "conversation_id": "pg-conv-01",
                "query": "What does error code NIM-ERR-4291 mean and how should clients retry?",
                "mode": "hybrid_rrf",
                "acl_tags": ["public"],
                "enable_rerank": True,
            },
        )
        assert sse_resp.status_code == 200
        assert sse_resp.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(sse_resp.text)
        assert events[-1][0] == "final"
        sse_trace_id = events[-1][1]["trace_id"]
        assert events[-1][1]["abstained"] is False
        assert events[-1][1]["citation_validity"] == 1.0

        denied = pipeline.run(
            "What is the quorum approval requirement for break-glass KMS vault access?",
            acl_tags=["public"],
        )
        assert denied["abstained"] is True

        with session_scope(session_factory) as session:
            persisted_sse = session.get(QueryTrace, sse_trace_id)
            assert persisted_sse is not None
            assert persisted_sse.rerank_enabled is True
            assert persisted_sse.conversation_id == "pg-conv-01"

            comparison = run_comparison(
                pipeline, REPO_ROOT / "eval" / "golden_dataset.json", top_k=5, session=session
            )
            eval_rows = session.scalars(
                select(EvalRun).where(EvalRun.run_group_id == comparison["run_group_id"])
            ).all()
        assert len(eval_rows) == 4
        assert {row.mode for row in eval_rows} == {
            "vector_only",
            "fts_only",
            "hybrid_rrf",
            "hybrid_rrf_rerank",
        }
        assert all(row.fact_recall > 0.0 for row in eval_rows)
    finally:
        engine.dispose()
