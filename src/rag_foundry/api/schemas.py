"""Pydantic v2 request and response schemas for the RAG Foundry HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_foundry.retrieval.types import RetrievalMode


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database_connected: bool
    schema_ready: bool
    document_count: int
    chunk_count: int
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    api_token_enabled: bool
    error: str | None = None


class DocumentItem(BaseModel):
    doc_id: str
    title: str
    source_path: str
    category: str
    acl_tags: list[str]
    content_hash: str
    version: int
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


class DocumentListResponse(BaseModel):
    count: int
    documents: list[DocumentItem]


class IngestDocumentInput(BaseModel):
    doc_id: str | None = None
    title: str | None = None
    source_path: str | None = None
    category: str | None = None
    acl_tags: list[str] | None = None
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[IngestDocumentInput] | None = None
    raw_markdown: str | None = None
    source_path: str | None = None
    acl_tags: list[str] | None = None
    category: str | None = None


class IngestOutcomeItem(BaseModel):
    doc_id: str
    source_path: str
    action: str
    version: int
    chunks_written: int
    content_hash: str


class IngestResponse(BaseModel):
    total_documents: int
    inserted: int
    updated: int
    unchanged: int
    total_chunks_written: int
    outcomes: list[IngestOutcomeItem]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    mode: RetrievalMode = "hybrid_rrf"
    category: str | None = None
    acl_tags: list[str] = Field(default_factory=lambda: ["public"])
    top_k: int = Field(default=5, ge=1, le=20)
    conversation_id: str | None = Field(default=None, max_length=64)
    chat_history: list[ChatMessage] | None = None
    enable_rerank: bool = True


class CitationItem(BaseModel):
    citation_id: str
    doc_id: str
    chunk_index: int
    section_path: str | None = None
    valid: bool


class RetrievedChunkItem(BaseModel):
    citation_id: str
    doc_id: str
    title: str
    chunk_index: int
    section_path: str
    content: str
    category: str
    acl_tags: list[str]
    vector_score: float
    fts_score: float
    rrf_score: float
    rerank_score: float = 0.0
    vector_rank: int | None = None
    fts_rank: int | None = None


class QueryResponse(BaseModel):
    trace_id: str
    conversation_id: str | None = None
    query: str
    standalone_query: str | None = None
    rewritten_query: str | None = None
    retrieval_mode: RetrievalMode
    rerank_enabled: bool = False
    category_filter: str | None = None
    acl_tags: list[str]
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[CitationItem]
    citation_validity: float
    retrieved_chunks: list[RetrievedChunkItem]
    node_path: list[str]
    step_latencies_ms: dict[str, float]
    total_latency_ms: float
    retry_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    llm_provider: str
    embedding_provider: str


class TraceSummaryItem(BaseModel):
    trace_id: str
    conversation_id: str | None = None
    query: str
    standalone_query: str | None = None
    rewritten_query: str | None = None
    retrieval_mode: str
    rerank_enabled: bool = False
    category_filter: str | None = None
    acl_tags: list[str]
    abstained: bool
    citation_validity: float
    node_path: list[str]
    step_latencies_ms: dict[str, float]
    total_latency_ms: float
    retry_count: int
    total_tokens: int
    estimated_cost_usd: float
    llm_provider: str
    embedding_provider: str
    created_at: datetime


class TraceListResponse(BaseModel):
    count: int
    traces: list[TraceSummaryItem]


class EvalRunItem(BaseModel):
    id: str
    run_group_id: str
    mode: str
    rerank_enabled: bool = False
    dataset_path: str
    dataset_size: int
    top_k: int
    llm_provider: str
    embedding_provider: str
    hit_at_k: float
    recall_at_k: float
    mrr: float
    citation_validity: float
    fact_recall: float = 0.0
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    created_at: datetime


class LatestEvalResponse(BaseModel):
    run_group_id: str | None = None
    runs: list[EvalRunItem]
