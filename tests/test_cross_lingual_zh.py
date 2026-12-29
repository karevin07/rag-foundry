"""Cross-lingual Traditional Chinese (zh-TW) query, follow-up, ACL, and export tests."""

from __future__ import annotations

import json
from pathlib import Path

from rag_foundry.config import Settings
from rag_foundry.demo_export import export_static_demo
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.parser import parse_markdown_document
from rag_foundry.ingestion.pipeline import load_documents_from_path
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings
from rag_foundry.providers.llm import GroundedMockChatModel
from rag_foundry.providers.zh_summaries import CHUNK_ZH_SUMMARIES
from rag_foundry.retrieval.hybrid import InMemoryHybridRetriever
from rag_foundry.retrieval.reranker import HeuristicReranker


def _assert_clean_formatting(text: str) -> None:
    assert "Section:" not in text
    assert "SET LOCAL" not in text
    assert "WITH (" not in text
    assert "CREATE INDEX" not in text
    assert ":." not in text
    assert ";." not in text
    assert ".." not in text


def test_zh_summary_map_covers_all_65_sample_chunks() -> None:
    settings = Settings()
    docs = load_documents_from_path(Path("data/sample_docs"))
    expected_ids: set[str] = set()
    for doc in docs:
        drafts = chunk_markdown(
            title=doc.title,
            body=doc.body,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        for draft in drafts:
            expected_ids.add(f"{doc.doc_id}#{draft.chunk_index}")
    assert len(expected_ids) == 65
    assert expected_ids == set(CHUNK_ZH_SUMMARIES.keys())


def test_zh_tw_hnsw_query_extracts_facts_and_citations(memory_pipeline: RAGPipeline) -> None:
    result = memory_pipeline.run(
        "ADR-007 為什麼選擇 pgvector HNSW 而非 IVFFlat？標準化的 m 與 ef_search 參數值是多少？",
        acl_tags=["public"],
        mode="hybrid_rrf",
        enable_rerank=True,
    )
    assert result["abstained"] is False
    assert result["citation_validity"] == 1.0
    _assert_clean_formatting(result["answer"])
    assert "根據您有權存取的 Nimbus 技術文件" in result["answer"]
    assert "標準化" in result["answer"]
    assert "m = 16" in result["answer"]
    assert "100" in result["answer"]
    assert any(c["doc_id"] == "nim-adr-pgvector" for c in result["citations"])


def test_zh_tw_multiturn_followup_contextualizes_and_retrieves_retention(
    memory_pipeline: RAGPipeline,
) -> None:
    history = [
        {"role": "user", "content": "請摘要 Nimbus 青銅層（Bronze）的儲存規格。"},
        {"role": "assistant", "content": "Bronze stores append-only Parquet payloads."},
    ]
    result = memory_pipeline.run(
        "那它的保留期限是幾天？",
        acl_tags=["public"],
        mode="hybrid_rrf",
        chat_history=history,
        enable_rerank=True,
    )
    assert result["abstained"] is False
    _assert_clean_formatting(result["answer"])
    assert "bronze" in result["standalone_query"].lower()
    assert "保留期限" in result["answer"]
    assert "90 days" in result["answer"].lower()
    assert any(c["doc_id"] == "nim-arch-lakehouse" for c in result["citations"])


def test_zh_tw_multidoc_incident_query(memory_pipeline: RAGPipeline) -> None:
    result = memory_pipeline.run(
        "INC-2026-0914 壓縮風暴如何改變 Iceberg 的 max_concurrent_tasks 與湖倉回填隔離規範？",
        acl_tags=["public"],
        mode="hybrid_rrf",
        enable_rerank=True,
    )
    assert result["abstained"] is False
    assert result["citation_validity"] == 1.0
    _assert_clean_formatting(result["answer"])
    assert "壓縮" in result["answer"]
    assert any(c["doc_id"] == "nim-pm-2026-09" for c in result["citations"])


def test_zh_tw_acl_boundary_public_abstains_security_answers(
    memory_pipeline: RAGPipeline,
) -> None:
    question = "緊急存取 KMS 金鑰庫需要幾人法定核准？最大工作階段逾時時間（TTL）是多久？"
    denied = memory_pipeline.run(question, acl_tags=["public"], mode="hybrid_rrf")
    allowed = memory_pipeline.run(question, acl_tags=["security"], mode="hybrid_rrf")

    assert denied["abstained"] is True
    assert "無法從您目前權限可存取的技術文件中找到足夠依據" in denied["answer"]
    assert all(c["doc_id"] != "nim-sec-breakglass" for c in denied["retrieved_chunks"])

    assert allowed["abstained"] is False
    assert allowed["citation_validity"] == 1.0
    _assert_clean_formatting(allowed["answer"])
    assert "法定核准" in allowed["answer"]
    assert "2-of-3" in allowed["answer"]
    assert "45 minutes" in allowed["answer"]
    assert any(c["doc_id"] == "nim-sec-breakglass" for c in allowed["citations"])


def test_zh_tw_unanswerable_payroll_query_abstains_after_retry(
    memory_pipeline: RAGPipeline,
) -> None:
    result = memory_pipeline.run(
        "Snowflake 預存程序如何自動計算員工薪資與獎金？",
        acl_tags=["public"],
        mode="hybrid_rrf",
    )
    assert result["abstained"] is True
    assert result["retry_count"] == 1
    assert "無法從您目前權限可存取的技術文件中找到足夠依據" in result["answer"]


def test_zh_tw_multiturn_followup_abstains_in_chinese(memory_pipeline: RAGPipeline) -> None:
    history = [
        {"role": "user", "content": "請問東京辦公室的員工薪資內網規則是什麼？"},
        {"role": "assistant", "content": "無法回答。"},
    ]
    result = memory_pipeline.run(
        "那它的子網段是多少？",
        acl_tags=["public"],
        mode="hybrid_rrf",
        chat_history=history,
    )
    assert result["abstained"] is True
    assert "無法從您目前權限可存取的技術文件中找到足夠依據" in result["answer"]


def test_zh_tw_custom_doc_falls_back_to_clean_extraction() -> None:
    settings = Settings(llm_provider="mock", embedding_provider="mock")
    embeddings = DeterministicHashEmbeddings(dim=settings.embedding_dim)
    retriever = InMemoryHybridRetriever(embeddings=embeddings)
    custom_doc = parse_markdown_document(
        "---\ndoc_id: custom-cache-spec\ntitle: Custom Cache Spec\n"
        "category: architecture\nacl_tags: [public]\n---\n\n"
        "# Custom Cache Spec\n\n"
        "Redis cluster latency stays below 4 ms with max TTL of 600 seconds.\n",
        source_path="custom_cache.md",
    )
    retriever.upsert_documents([custom_doc])
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        chat_model=GroundedMockChatModel(),
        reranker=HeuristicReranker(),
    )
    result = pipeline.run(
        "Redis 延遲與 TTL 上限是多少？",
        acl_tags=["public"],
        mode="hybrid_rrf",
    )
    assert result["abstained"] is False
    assert "根據您有權存取的 Nimbus 技術文件" in result["answer"]
    assert "600 seconds" in result["answer"]
    assert "[custom-cache-spec#0]" in result["answer"]


def test_export_demo_includes_zh_tw_bridges(tmp_path: Path) -> None:
    output_dir = tmp_path / "_site"
    summary = export_static_demo(output_dir=output_dir)
    assert summary["snapshot_bytes"] < 512 * 1024

    snapshot = json.loads((output_dir / "demo-data/snapshot.json").read_text(encoding="utf-8"))
    lexicon = snapshot["lexicon"]
    assert "保留期限" in lexicon["zh_term_bridges"]
    assert "緊急存取" in lexicon["zh_term_bridges"]
    assert len(lexicon["zh_followup_prefixes"]) >= 5
    assert len(lexicon["zh_followup_pronouns"]) >= 5
    assert len(snapshot["chunk_zh_summaries"]) == 65
