"""Unit tests for embeddings, provider factories, pricing, and citation validation."""

from __future__ import annotations

import math

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_foundry.config import Settings
from rag_foundry.graph.citations import verify_citations
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings, build_embeddings
from rag_foundry.providers.llm import GroundedMockChatModel, build_chat_model
from rag_foundry.providers.pricing import estimate_cost_usd
from rag_foundry.retrieval.reranker import HeuristicReranker, LLMReranker
from rag_foundry.retrieval.types import RetrievedChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def test_deterministic_hash_embeddings_properties() -> None:
    embedder = DeterministicHashEmbeddings(dim=384)
    v1 = embedder.embed_query("privacy masking of personal information in Silver layer")
    v2 = embedder.embed_query("privacy masking of personal information in Silver layer")
    v_para = embedder.embed_query("PII redaction and tokenization for sensitive data")
    v_unrel = embedder.embed_query("Tokyo office WireGuard subnet CIDR routing")

    assert len(v1) == 384
    assert v1 == v2
    assert abs(math.sqrt(sum(x * x for x in v1)) - 1.0) < 1e-4
    assert _cosine(v1, v_para) > _cosine(v1, v_unrel)


def test_provider_factories_validate_missing_keys_and_instantiate_cleanly() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_chat_model(Settings(llm_provider="openai", openai_api_key=""))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_embeddings(Settings(embedding_provider="openai", openai_api_key=""))
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_chat_model(Settings(llm_provider="gemini", gemini_api_key=""))
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_embeddings(Settings(embedding_provider="gemini", gemini_api_key=""))

    openai_llm = build_chat_model(
        Settings(llm_provider="openai", openai_api_key="dummy-openai-token")
    )
    openai_emb = build_embeddings(
        Settings(embedding_provider="openai", openai_api_key="dummy-openai-token")
    )
    gemini_llm = build_chat_model(
        Settings(llm_provider="gemini", gemini_api_key="dummy-gemini-token")
    )
    gemini_emb = build_embeddings(
        Settings(embedding_provider="gemini", gemini_api_key="dummy-gemini-token")
    )

    assert type(openai_llm).__name__ == "ChatOpenAI"
    assert type(openai_emb).__name__ == "OpenAIEmbeddings"
    assert type(gemini_llm).__name__ == "ChatGoogleGenerativeAI"
    assert type(gemini_emb).__name__ == "GoogleGenerativeAIEmbeddings"


def test_verify_citations_and_pricing() -> None:
    chunks = [
        RetrievedChunk(
            doc_id="nim-adr-pgvector",
            title="ADR-007",
            chunk_index=2,
            section_path="Decision",
            content="HNSW uses m=16.",
            category="adr",
            acl_tags=["public"],
        )
    ]

    cites, validity = verify_citations("HNSW uses m=16 [nim-adr-pgvector#2].", chunks)
    assert validity == 1.0
    assert len(cites) == 1
    assert cites[0]["valid"] is True

    cites_mixed, validity_mixed = verify_citations(
        "Claim A [nim-adr-pgvector#2]. Claim B [nim-adr-pgvector#99].", chunks
    )
    assert validity_mixed == 0.5
    assert [c["valid"] for c in cites_mixed] == [True, False]

    cites_none, validity_none = verify_citations("Answer without any citation.", chunks)
    assert cites_none == []
    assert validity_none == 0.0

    _, validity_abstained = verify_citations("Cannot answer.", [], abstained=True)
    assert validity_abstained == 1.0

    assert estimate_cost_usd("mock", "grounded-mock-v1", 500, 100) == 0.0
    assert estimate_cost_usd("openai", "gpt-4o-mini", 1000, 500) > 0.0


def test_mock_generator_strips_section_headers_and_extracts_facts() -> None:
    model = GroundedMockChatModel()
    evidence = (
        "QUERY: What m and ef_search values are standardized for pgvector HNSW?\n\n"
        "--- CHUNK [nim-adr-pgvector#4] (vec=0.4500, fts=0.5200, rrf=0.0320, rerank=0.8100) ---\n"
        "Section: ADR-007 > Decision > pgvector HNSW parameters\n"
        "We standardize on **PostgreSQL 16 + `pgvector` HNSW** with the following parameters:\n\n"
        "```sql\n"
        "CREATE INDEX ix_document_chunks_embedding_hnsw\n"
        "ON document_chunks\n"
        "WITH (m = 16, ef_construction = 64);\n"
        "SET LOCAL hnsw.ef_search = 100;\n"
        "```\n\n"
        "- `m = 16` balances graph connectivity and RAM footprint (~1.5x vector storage).\n"
        "- `hnsw.ef_search = 100` provides >95% Recall@10 over filtered subsets.\n"
        "--- END CHUNK ---"
    )
    reply = model.invoke(
        [
            SystemMessage(content="[TASK:GENERATE] Cite facts accurately."),
            HumanMessage(content=evidence),
        ]
    )
    text = str(reply.content)
    assert "Section:" not in text
    assert "SET LOCAL" not in text
    assert "WITH (" not in text
    assert "CREATE INDEX" not in text
    assert "parameters:" not in text
    assert ":." not in text
    assert ";." not in text
    assert ".." not in text
    assert "m = 16" in text
    assert "hnsw.ef_search = 100" in text
    assert "[nim-adr-pgvector#4]" in text


def test_mock_generator_skips_mid_fence_overlap_fragments() -> None:
    model = GroundedMockChatModel()
    evidence = (
        "QUERY: What is the compaction concurrency cap?\n\n"
        "--- CHUNK [nim-arch-lakehouse#5] (vec=0.4500, fts=0.5200, rrf=0.0320, rerank=0.8100) ---\n"
        "Section: Lakehouse > Compaction\n"
        "500\n  target_file_size_mb: 256\n  max_concurrent_tasks: 8\n```\n\n"
        "Compaction concurrency is capped at **8 concurrent tasks** per warehouse cluster.\n"
        "--- END CHUNK ---"
    )
    reply = model.invoke(
        [
            SystemMessage(content="[TASK:GENERATE] Cite facts accurately."),
            HumanMessage(content=evidence),
        ]
    )
    text = str(reply.content)
    assert "target_file_size_mb" not in text
    assert "8 concurrent tasks" in text
    assert "[nim-arch-lakehouse#5]" in text


class _MalformedRerankLLM:
    def invoke(self, messages):
        return AIMessage(content="not-json-at-all")


def test_heuristic_and_llm_reranker_with_fallback() -> None:
    generic = RetrievedChunk(
        doc_id="doc-generic",
        title="Overview",
        chunk_index=0,
        section_path="Overview",
        content="General overview of storage and query performance notes.",
        category="architecture",
        acl_tags=["public"],
        vector_score=0.42,
        fts_score=0.10,
        rrf_score=0.030,
    )
    exact = RetrievedChunk(
        doc_id="nim-adr-schema-evolution",
        title="ADR-011 Schema Evolution",
        chunk_index=2,
        section_path="Decision > Compatibility",
        content="CI rejects breaking changes with error code NIM-SCH-4091 and 14-day deprecation.",
        category="adr",
        acl_tags=["public"],
        vector_score=0.35,
        fts_score=0.40,
        rrf_score=0.025,
    )
    reranker = HeuristicReranker()
    ranked = reranker.rerank("When does CI emit NIM-SCH-4091?", [generic, exact], top_k=2)
    assert ranked[0].doc_id == "nim-adr-schema-evolution"
    assert ranked[0].rerank_score > ranked[1].rerank_score

    # Valid LLM reranker path via GroundedMockChatModel
    llm_reranker = LLMReranker(chat_model=GroundedMockChatModel(), fallback=reranker)
    llm_ranked = llm_reranker.rerank("When does CI emit NIM-SCH-4091?", [generic, exact], top_k=2)
    assert llm_ranked[0].doc_id == "nim-adr-schema-evolution"
    assert llm_ranked[0].rerank_score > 0.0

    # Malformed LLM output falls back cleanly to heuristic ordering
    fallback_reranker = LLMReranker(chat_model=_MalformedRerankLLM(), fallback=reranker)
    fallback_ranked = fallback_reranker.rerank(
        "When does CI emit NIM-SCH-4091?", [generic, exact], top_k=2
    )
    assert fallback_ranked[0].doc_id == "nim-adr-schema-evolution"
