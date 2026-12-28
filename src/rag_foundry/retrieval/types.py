"""Shared retrieval types and protocol definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

RetrievalMode = Literal["hybrid_rrf", "vector_only", "fts_only"]


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with individual and fused ranking signals."""

    doc_id: str
    title: str
    chunk_index: int
    section_path: str
    content: str
    category: str
    acl_tags: list[str]
    vector_score: float = 0.0
    fts_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    vector_rank: int | None = None
    fts_rank: int | None = None

    @property
    def citation_id(self) -> str:
        return f"{self.doc_id}#{self.chunk_index}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation_id"] = self.citation_id
        data["vector_score"] = round(self.vector_score, 6)
        data["fts_score"] = round(self.fts_score, 6)
        data["rrf_score"] = round(self.rrf_score, 6)
        data["rerank_score"] = round(self.rerank_score, 6)
        return data


class Retriever(Protocol):
    """Protocol implemented by pgvector and in-memory hybrid retrievers."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rrf",
        category: str | None = None,
        acl_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks subject to category and ACL permissions."""
        ...
