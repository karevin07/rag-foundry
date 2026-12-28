"""State schema for the LangGraph Corrective RAG workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from rag_foundry.retrieval.types import RetrievalMode, RetrievedChunk


class RAGState(TypedDict, total=False):
    """Typed workflow state carried across LangGraph nodes."""

    trace_id: str
    conversation_id: str | None
    chat_history: list[dict[str, str]]
    query: str
    standalone_query: str
    active_query: str
    rewritten_query: str | None
    mode: RetrievalMode
    category: str | None
    acl_tags: list[str]
    top_k: int
    candidate_k: int
    rerank_enabled: bool
    max_retries: int
    retry_count: int

    analysis: dict[str, Any]
    retrieved_chunks: list[RetrievedChunk]
    evidence_sufficient: bool
    grade_reason: str

    answer: str
    abstained: bool
    abstention_reason: str | None
    citations: list[dict[str, Any]]
    citation_validity: float

    node_path: list[str]
    step_latencies_ms: dict[str, float]
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
