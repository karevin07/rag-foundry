"""Workflow tests for LangGraph Corrective RAG, reranking, multi-turn rewrite, and streaming."""

from rag_foundry.graph.workflow import RAGPipeline


def test_answerable_query_produces_verified_citations_and_facts(
    memory_pipeline: RAGPipeline,
) -> None:
    result = memory_pipeline.run(
        "Why did ADR-007 select pgvector HNSW instead of IVFFlat, "
        "and what m and ef_search values are standardized?",
        acl_tags=["public"],
        mode="hybrid_rrf",
        enable_rerank=True,
    )

    assert result["abstained"] is False
    assert result["citation_validity"] == 1.0
    assert result["rerank_enabled"] is True
    assert "rerank_evidence" in result["node_path"]
    assert result["retrieved_chunks"][0]["rerank_score"] > 0.0
    assert "Section:" not in result["answer"]
    assert "m = 16" in result["answer"]
    assert "100" in result["answer"]
    assert any(c["doc_id"] == "nim-adr-pgvector" for c in result["citations"])
    assert result["node_path"][0] == "analyze_query"
    assert result["node_path"][-1] == "generate_cited_answer"
    assert result["total_tokens"] > 0
    assert result["total_latency_ms"] >= 0.0


def test_disable_rerank_skips_rerank_node(memory_pipeline: RAGPipeline) -> None:
    result = memory_pipeline.run(
        "What does error code NIM-ERR-4291 mean?",
        acl_tags=["public"],
        mode="hybrid_rrf",
        enable_rerank=False,
    )
    assert result["rerank_enabled"] is False
    assert "rerank_evidence" not in result["node_path"]
    assert result["abstained"] is False


def test_multiturn_followup_contextualizes_standalone_query(
    memory_pipeline: RAGPipeline,
) -> None:
    history = [
        {"role": "user", "content": "Summarize the Nimbus Bronze layer storage specifications."},
        {
            "role": "assistant",
            "content": "Bronze stores append-only Parquet payloads at 128 MB to 256 MB.",
        },
    ]
    result = memory_pipeline.run(
        "What about its retention window?",
        acl_tags=["public"],
        mode="hybrid_rrf",
        chat_history=history,
    )
    assert result["abstained"] is False
    assert "bronze" in result["standalone_query"].lower()
    assert "90 days" in result["answer"].lower()
    assert "Section:" not in result["answer"]
    assert any(c["doc_id"] == "nim-arch-lakehouse" for c in result["citations"])


def test_pipeline_stream_yields_lifecycle_deltas_and_final(memory_pipeline: RAGPipeline) -> None:
    events = list(
        memory_pipeline.stream(
            "What is the RTO and RPO target for eu-central-1 DR failover?",
            acl_tags=["public"],
            mode="hybrid_rrf",
        )
    )
    names = [evt["event"] for evt in events]
    assert "node_complete" in names
    assert "answer_delta" in names
    assert names[-1] == "final"

    node_names = [evt["data"]["node"] for evt in events if evt["event"] == "node_complete"]
    assert "rerank_evidence" in node_names
    final_data = events[-1]["data"]
    assert final_data["abstained"] is False
    assert final_data["citation_validity"] == 1.0
    assert "15 minutes" in final_data["answer"]


def test_unanswerable_query_retries_once_then_abstains(memory_pipeline: RAGPipeline) -> None:
    result = memory_pipeline.run(
        "How is employee payroll bonus calculation automated inside Snowflake stored procedures?",
        acl_tags=["public"],
        mode="hybrid_rrf",
    )

    assert result["abstained"] is True
    assert result["retry_count"] == 1
    assert "rewrite_query" in result["node_path"]
    assert result["node_path"][-1] == "abstain"
    assert result["rewritten_query"] is not None
    assert "hybrid_retrieve_2" in result["step_latencies_ms"]


def test_acl_boundary_public_abstains_security_answers(memory_pipeline: RAGPipeline) -> None:
    question = (
        "What is the quorum approval requirement and maximum session TTL "
        "for break-glass KMS vault access?"
    )
    denied = memory_pipeline.run(question, acl_tags=["public"], mode="hybrid_rrf")
    allowed = memory_pipeline.run(question, acl_tags=["security"], mode="hybrid_rrf")

    assert denied["abstained"] is True
    assert all(c["doc_id"] != "nim-sec-breakglass" for c in denied["retrieved_chunks"])

    assert allowed["abstained"] is False
    assert allowed["citation_validity"] == 1.0
    assert "2-of-3" in allowed["answer"]
    assert any(c["doc_id"] == "nim-sec-breakglass" for c in allowed["citations"])
