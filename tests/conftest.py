"""Shared pytest fixtures using deterministic offline providers and sample docs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_foundry.api.app import create_app
from rag_foundry.config import Settings
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.parser import ParsedDocument
from rag_foundry.ingestion.pipeline import load_documents_from_path
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings
from rag_foundry.providers.llm import GroundedMockChatModel
from rag_foundry.retrieval.hybrid import InMemoryHybridRetriever
from rag_foundry.retrieval.reranker import HeuristicReranker

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = REPO_ROOT / "data" / "sample_docs"
GOLDEN_DATASET_PATH = REPO_ROOT / "eval" / "golden_dataset.json"


class InMemoryAppRepository:
    """Pure-Python repository double implementing AppRepository for API tests."""

    def __init__(self, retriever: InMemoryHybridRetriever) -> None:
        self.retriever = retriever
        self.docs: dict[str, dict[str, Any]] = {}
        self.traces: list[dict[str, Any]] = []
        self.eval_group_id: str | None = None
        self.eval_runs: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        return {
            "database_connected": True,
            "schema_ready": True,
            "document_count": len(self.docs),
            "chunk_count": sum(d["chunk_count"] for d in self.docs.values()),
        }

    def list_documents(
        self, *, category: str | None = None, acl_tag: str | None = None
    ) -> list[dict[str, Any]]:
        results = list(self.docs.values())
        if category:
            results = [d for d in results if d["category"] == category.lower()]
        if acl_tag:
            results = [d for d in results if acl_tag.lower() in d["acl_tags"]]
        return sorted(results, key=lambda d: d["doc_id"])

    def ingest(self, documents: list[ParsedDocument]) -> dict[str, Any]:
        inserted = 0
        updated = 0
        unchanged = 0
        chunks_written = 0
        outcomes: list[dict[str, Any]] = []

        for doc in documents:
            existing = self.docs.get(doc.doc_id)
            if existing is not None and existing["content_hash"] == doc.content_hash:
                unchanged += 1
                outcomes.append(
                    {
                        "doc_id": doc.doc_id,
                        "source_path": doc.source_path,
                        "action": "unchanged",
                        "version": existing["version"],
                        "chunks_written": 0,
                        "content_hash": doc.content_hash,
                    }
                )
                continue

            drafts = chunk_markdown(title=doc.title, body=doc.body)
            written = self.retriever.upsert_documents([doc])
            version = 1 if existing is None else existing["version"] + 1
            action = "inserted" if existing is None else "updated"
            if existing is None:
                inserted += 1
            else:
                updated += 1
            chunks_written += written

            self.docs[doc.doc_id] = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_path": doc.source_path,
                "category": doc.category,
                "acl_tags": doc.acl_tags,
                "content_hash": doc.content_hash,
                "version": version,
                "chunk_count": len(drafts),
                "metadata": doc.metadata,
                "updated_at": datetime.now(timezone.utc),
            }
            outcomes.append(
                {
                    "doc_id": doc.doc_id,
                    "source_path": doc.source_path,
                    "action": action,
                    "version": version,
                    "chunks_written": written,
                    "content_hash": doc.content_hash,
                }
            )

        return {
            "total_documents": len(documents),
            "inserted": inserted,
            "updated": updated,
            "unchanged": unchanged,
            "total_chunks_written": chunks_written,
            "outcomes": outcomes,
        }

    def save_trace(self, result: dict[str, Any]) -> None:
        self.traces.insert(
            0,
            {
                "trace_id": result["trace_id"],
                "conversation_id": result.get("conversation_id"),
                "query": result["query"],
                "standalone_query": result.get("standalone_query"),
                "rewritten_query": result.get("rewritten_query"),
                "retrieval_mode": result["retrieval_mode"],
                "rerank_enabled": bool(result.get("rerank_enabled", False)),
                "category_filter": result.get("category_filter"),
                "acl_tags": result["acl_tags"],
                "answer": result["answer"],
                "abstained": result["abstained"],
                "citation_validity": result["citation_validity"],
                "node_path": result["node_path"],
                "step_latencies_ms": result["step_latencies_ms"],
                "total_latency_ms": result["total_latency_ms"],
                "retry_count": result["retry_count"],
                "total_tokens": result["total_tokens"],
                "estimated_cost_usd": result["estimated_cost_usd"],
                "llm_provider": result["llm_provider"],
                "embedding_provider": result["embedding_provider"],
                "created_at": datetime.now(timezone.utc),
            },
        )

    def get_conversation_history(
        self, conversation_id: str, *, limit: int = 5
    ) -> list[dict[str, str]]:
        if not conversation_id:
            return []
        matching = [t for t in self.traces if t.get("conversation_id") == conversation_id][:limit]
        history: list[dict[str, str]] = []
        for row in reversed(matching):
            history.append({"role": "user", "content": row["query"]})
            history.append({"role": "assistant", "content": row["answer"]})
        return history

    def list_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        return self.traces[:limit]

    def latest_eval(self) -> tuple[str | None, list[dict[str, Any]]]:
        return self.eval_group_id, self.eval_runs


@pytest.fixture
def mock_settings() -> Settings:
    return Settings(
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dim=384,
        api_token="",
    )


@pytest.fixture
def sample_documents() -> list[ParsedDocument]:
    return load_documents_from_path(SAMPLE_DOCS_DIR)


@pytest.fixture
def embeddings() -> DeterministicHashEmbeddings:
    return DeterministicHashEmbeddings(dim=384)


@pytest.fixture
def memory_retriever(
    embeddings: DeterministicHashEmbeddings,
    sample_documents: list[ParsedDocument],
) -> InMemoryHybridRetriever:
    retriever = InMemoryHybridRetriever(embeddings=embeddings, rrf_k=60)
    retriever.upsert_documents(sample_documents)
    return retriever


@pytest.fixture
def memory_pipeline(
    mock_settings: Settings,
    memory_retriever: InMemoryHybridRetriever,
) -> RAGPipeline:
    return RAGPipeline(
        settings=mock_settings,
        retriever=memory_retriever,
        chat_model=GroundedMockChatModel(),
        reranker=HeuristicReranker(),
    )


@pytest.fixture
def api_client(
    mock_settings: Settings,
    embeddings: DeterministicHashEmbeddings,
    sample_documents: list[ParsedDocument],
) -> tuple[TestClient, InMemoryAppRepository]:
    retriever = InMemoryHybridRetriever(embeddings=embeddings, rrf_k=60)
    repo = InMemoryAppRepository(retriever=retriever)
    repo.ingest(sample_documents)
    pipeline = RAGPipeline(
        settings=mock_settings,
        retriever=retriever,
        chat_model=GroundedMockChatModel(),
        reranker=HeuristicReranker(),
    )
    app = create_app(settings=mock_settings, pipeline=pipeline, repository=repo)
    return TestClient(app), repo
