"""FastAPI endpoint tests covering Web UI, SSE, multi-turn sessions, request IDs, and auth."""

import json

from fastapi.testclient import TestClient

from rag_foundry.api.app import create_app
from rag_foundry.config import Settings
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings
from rag_foundry.providers.llm import GroundedMockChatModel
from rag_foundry.retrieval.hybrid import InMemoryHybridRetriever
from rag_foundry.retrieval.reranker import HeuristicReranker
from tests.conftest import InMemoryAppRepository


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


def test_web_ui_health_documents_query_and_traces(
    api_client: tuple[TestClient, InMemoryAppRepository],
) -> None:
    client, _repo = api_client

    home = client.get("/")
    assert home.status_code == 200
    assert "RAG Foundry" in home.text
    assert "X-Request-ID" in home.headers

    custom_id = client.get("/health", headers={"X-Request-ID": "req-demo-123"})
    assert custom_id.status_code == 200
    assert custom_id.headers["X-Request-ID"] == "req-demo-123"
    assert custom_id.json()["document_count"] == 13
    assert custom_id.json()["llm_provider"] == "mock"

    docs = client.get("/api/v1/documents")
    assert docs.status_code == 200
    assert docs.json()["count"] == 13

    sec_docs = client.get("/api/v1/documents?acl_tag=security")
    assert sec_docs.status_code == 200
    assert any(d["doc_id"] == "nim-sec-breakglass" for d in sec_docs.json()["documents"])

    answer_resp = client.post(
        "/api/v1/query",
        json={
            "query": "What does NIM-ERR-4291 mean and how should clients retry HTTP 429?",
            "mode": "hybrid_rrf",
            "acl_tags": ["public"],
            "enable_rerank": True,
        },
    )
    assert answer_resp.status_code == 200
    payload = answer_resp.json()
    assert payload["abstained"] is False
    assert payload["citation_validity"] == 1.0
    assert payload["rerank_enabled"] is True
    assert "rerank_evidence" in payload["node_path"]
    assert "Section:" not in payload["answer"]
    assert any(c["doc_id"] == "nim-api-ratelimit" for c in payload["citations"])

    abstain_resp = client.post(
        "/api/v1/query",
        json={
            "query": "What is the quorum approval requirement for break-glass KMS vault access?",
            "mode": "hybrid_rrf",
            "acl_tags": ["public"],
        },
    )
    assert abstain_resp.status_code == 200
    assert abstain_resp.json()["abstained"] is True

    traces = client.get("/api/v1/traces")
    assert traces.status_code == 200
    assert traces.json()["count"] == 2

    eval_latest = client.get("/api/v1/eval/latest")
    assert eval_latest.status_code == 200
    assert eval_latest.json()["runs"] == []


def test_multiturn_conversation_and_sse_streaming(
    api_client: tuple[TestClient, InMemoryAppRepository],
) -> None:
    client, _repo = api_client
    conv_id = "conv-api-test-01"

    turn1 = client.post(
        "/api/v1/query",
        json={
            "conversation_id": conv_id,
            "query": "Summarize the Nimbus Bronze layer storage specifications.",
            "mode": "hybrid_rrf",
            "acl_tags": ["public"],
        },
    )
    assert turn1.status_code == 200
    assert turn1.json()["conversation_id"] == conv_id
    assert turn1.json()["abstained"] is False

    # Turn 2 sends no chat_history; server must load it from conversation_id traces.
    turn2 = client.post(
        "/api/v1/query",
        json={
            "conversation_id": conv_id,
            "query": "What about its retention window?",
            "mode": "hybrid_rrf",
            "acl_tags": ["public"],
        },
    )
    assert turn2.status_code == 200
    t2_data = turn2.json()
    assert "bronze" in t2_data["standalone_query"].lower()
    assert t2_data["abstained"] is False
    assert "90 days" in t2_data["answer"].lower()

    stream_resp = client.post(
        "/api/v1/query/stream",
        json={
            "conversation_id": conv_id,
            "query": "What does SLO-DQ-04 specify for monthly freshness error budget?",
            "mode": "hybrid_rrf",
            "acl_tags": ["public"],
            "enable_rerank": True,
        },
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    assert "X-Request-ID" in stream_resp.headers

    events = _parse_sse(stream_resp.text)
    event_names = [name for name, _ in events]
    assert "node_complete" in event_names
    assert "answer_delta" in event_names
    assert event_names[-1] == "final"
    final_payload = events[-1][1]
    assert final_payload["abstained"] is False
    assert "43 minutes" in final_payload["answer"]

    traces = client.get("/api/v1/traces")
    assert traces.json()["count"] == 3
    assert any(t["trace_id"] == final_payload["trace_id"] for t in traces.json()["traces"])


def test_ingest_idempotency_and_optional_api_token() -> None:
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        api_token="unit-test-write-secret",
    )
    embeddings = DeterministicHashEmbeddings(dim=384)
    retriever = InMemoryHybridRetriever(embeddings=embeddings)
    repo = InMemoryAppRepository(retriever=retriever)
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        chat_model=GroundedMockChatModel(),
        reranker=HeuristicReranker(),
    )
    client = TestClient(create_app(settings=settings, pipeline=pipeline, repository=repo))

    body = {
        "documents": [
            {
                "doc_id": "test-doc-01",
                "title": "Test Doc",
                "category": "architecture",
                "acl_tags": ["public"],
                "content": "# Test Doc\n\nDeterministic idempotent ingestion content.",
            }
        ]
    }

    unauth = client.post("/api/v1/documents/ingest", json=body)
    assert unauth.status_code == 401

    wrong = client.post(
        "/api/v1/documents/ingest",
        json=body,
        headers={"Authorization": "Bearer wrong-value"},
    )
    assert wrong.status_code == 401

    first = client.post(
        "/api/v1/documents/ingest",
        json=body,
        headers={"Authorization": "Bearer unit-test-write-secret"},
    )
    assert first.status_code == 200
    assert first.json()["inserted"] == 1
    assert first.json()["unchanged"] == 0

    second = client.post(
        "/api/v1/documents/ingest",
        json=body,
        headers={"X-API-Token": "unit-test-write-secret"},
    )
    assert second.status_code == 200
    assert second.json()["inserted"] == 0
    assert second.json()["unchanged"] == 1
    assert second.json()["total_chunks_written"] == 0
