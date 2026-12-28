"""Unit tests for Reciprocal Rank Fusion, ACL isolation, and category filtering."""

from rag_foundry.retrieval.hybrid import InMemoryHybridRetriever, reciprocal_rank_fusion
from rag_foundry.retrieval.types import RetrievedChunk


def _make_chunk(doc_id: str, idx: int, *, vec: float = 0.0, fts: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        doc_id=doc_id,
        title=doc_id,
        chunk_index=idx,
        section_path="Section",
        content="Sample content",
        category="architecture",
        acl_tags=["public"],
        vector_score=vec,
        fts_score=fts,
    )


def test_reciprocal_rank_fusion_promotes_shared_hits() -> None:
    vec_hits = [
        _make_chunk("doc-a", 0, vec=0.90),
        _make_chunk("doc-b", 0, vec=0.80),
        _make_chunk("doc-c", 0, vec=0.70),
    ]
    fts_hits = [
        _make_chunk("doc-b", 0, fts=0.60),
        _make_chunk("doc-d", 0, fts=0.50),
    ]
    fused = reciprocal_rank_fusion(vec_hits, fts_hits, top_k=3, rrf_k=60)

    assert fused[0].doc_id == "doc-b"
    assert fused[0].vector_rank == 2
    assert fused[0].fts_rank == 1
    assert fused[0].vector_score == 0.80
    assert fused[0].fts_score == 0.60
    expected_rrf = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs(fused[0].rrf_score - expected_rrf) < 1e-9


def test_in_memory_retriever_enforces_acl_and_category(
    memory_retriever: InMemoryHybridRetriever,
) -> None:
    denied = memory_retriever.retrieve(
        "quorum approval break-glass KMS vault",
        acl_tags=["public"],
        mode="hybrid_rrf",
    )
    assert all(chunk.doc_id != "nim-sec-breakglass" for chunk in denied)

    empty_acl = memory_retriever.retrieve("pgvector HNSW", acl_tags=[], mode="hybrid_rrf")
    assert empty_acl == []

    allowed = memory_retriever.retrieve(
        "quorum approval break-glass KMS vault",
        acl_tags=["security"],
        mode="hybrid_rrf",
    )
    assert any(chunk.doc_id == "nim-sec-breakglass" for chunk in allowed)

    filtered = memory_retriever.retrieve(
        "compaction",
        acl_tags=["public"],
        category="adr",
        mode="vector_only",
    )
    assert all(chunk.category == "adr" for chunk in filtered)
