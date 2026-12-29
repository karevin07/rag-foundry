"""Export a self-contained static mock demo site suitable for GitHub Pages."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_foundry.config import Settings
from rag_foundry.eval.runner import run_comparison
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.pipeline import load_documents_from_path
from rag_foundry.providers.embeddings import DeterministicHashEmbeddings
from rag_foundry.providers.llm import GroundedMockChatModel
from rag_foundry.providers.text_features import (
    BRAND_NOISE_WORDS,
    CONCEPT_GROUPS,
    STOPWORDS,
    ZH_FOLLOWUP_PREFIXES,
    ZH_FOLLOWUP_PRONOUNS,
    ZH_TERM_BRIDGES,
    canonical_concepts,
    extract_raw_tokens,
    extract_salient_tokens,
    stem_token,
)
from rag_foundry.providers.zh_summaries import CHUNK_ZH_SUMMARIES
from rag_foundry.retrieval.hybrid import InMemoryHybridRetriever
from rag_foundry.retrieval.reranker import HeuristicReranker

WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC_FILES = ("styles.css", "app.js", "demo_engine.js")

_DEMO_SCRIPT_BLOCK = (
    "<script>window.RAG_FOUNDRY_STATIC_DEMO = true;</script>\n"
    '  <script src="./static/demo_engine.js"></script>\n'
    '  <script src="./static/app.js"></script>'
)


_FAVICON_TAG = (
    '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,'
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='7' fill='%232563eb'/%3E"
    "%3Ctext x='16' y='21' font-family='sans-serif' font-weight='800' font-size='15' "
    "text-anchor='middle' fill='white'%3ERF%3C/text%3E%3C/svg%3E\" />"
)


def _transform_index_html(raw_html: str) -> str:
    """Rewrite root-absolute /static/ paths to relative paths and inject static demo scripts."""
    html = raw_html.replace('href="/static/styles.css"', 'href="./static/styles.css"')
    html = html.replace("</head>", f"  {_FAVICON_TAG}\n</head>")
    html = html.replace('<script src="/static/app.js"></script>', _DEMO_SCRIPT_BLOCK)
    if '"/static/' in html or "'/static/" in html:
        raise ValueError("Exported index.html still contains a root-absolute /static/ path.")
    if "window.RAG_FOUNDRY_STATIC_DEMO = true" not in html:
        raise ValueError("Failed to inject RAG_FOUNDRY_STATIC_DEMO flag into index.html.")
    return html


def _to_trace_summary(result: dict[str, Any], *, created_at: str) -> dict[str, Any]:
    return {
        "trace_id": result["trace_id"],
        "conversation_id": result.get("conversation_id"),
        "query": result["query"],
        "standalone_query": result.get("standalone_query"),
        "rewritten_query": result.get("rewritten_query"),
        "retrieval_mode": result["retrieval_mode"],
        "rerank_enabled": bool(result.get("rerank_enabled", False)),
        "category_filter": result.get("category_filter"),
        "acl_tags": list(result.get("acl_tags", ["public"])),
        "abstained": bool(result["abstained"]),
        "citation_validity": float(result["citation_validity"]),
        "node_path": list(result.get("node_path", [])),
        "step_latencies_ms": dict(result.get("step_latencies_ms", {})),
        "total_latency_ms": float(result["total_latency_ms"]),
        "retry_count": int(result["retry_count"]),
        "total_tokens": int(result["total_tokens"]),
        "estimated_cost_usd": float(result["estimated_cost_usd"]),
        "llm_provider": result["llm_provider"],
        "embedding_provider": result["embedding_provider"],
        "created_at": created_at,
    }


def _build_seed_traces(pipeline: RAGPipeline, *, created_at: str) -> list[dict[str, Any]]:
    """Generate representative offline traces so the Query Traces tab is populated on load."""
    hnsw_res = pipeline.run(
        "Why did ADR-007 select pgvector HNSW instead of IVFFlat, "
        "and what m and ef_search values are standardized?",
        mode="hybrid_rrf",
        acl_tags=["public"],
        enable_rerank=True,
    )

    conv_id = "conv-demo-01"
    turn1_query = "Summarize the Nimbus Bronze layer storage specifications."
    turn1_res = pipeline.run(
        turn1_query,
        mode="hybrid_rrf",
        acl_tags=["public"],
        conversation_id=conv_id,
        enable_rerank=True,
    )
    followup_res = pipeline.run(
        "What about its retention window?",
        mode="hybrid_rrf",
        acl_tags=["public"],
        conversation_id=conv_id,
        chat_history=[
            {"role": "user", "content": turn1_query},
            {"role": "assistant", "content": turn1_res["answer"]},
        ],
        enable_rerank=True,
    )

    kms_denied_res = pipeline.run(
        "What is the quorum approval requirement and maximum session TTL "
        "for break-glass KMS vault access?",
        mode="hybrid_rrf",
        acl_tags=["public"],
        enable_rerank=True,
    )
    unanswerable_res = pipeline.run(
        "How is employee payroll bonus calculation automated inside Snowflake stored procedures?",
        mode="hybrid_rrf",
        acl_tags=["public"],
        enable_rerank=True,
    )

    ordered_newest_first = [unanswerable_res, kms_denied_res, followup_res, hnsw_res]
    return [_to_trace_summary(res, created_at=created_at) for res in ordered_newest_first]


def export_static_demo(
    output_dir: Path,
    *,
    docs_path: Path = Path("data/sample_docs"),
    dataset_path: Path = Path("eval/golden_dataset.json"),
    top_k: int = 5,
) -> dict[str, Any]:
    """Build a static mock demo bundle (HTML/CSS/JS + snapshot.json) with zero DB dependency."""
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        reranker_provider="heuristic",
    )
    documents = load_documents_from_path(docs_path)
    if not documents:
        raise ValueError(f"No Markdown documents found in {docs_path}")

    embeddings = DeterministicHashEmbeddings(dim=settings.embedding_dim)
    chat_model = GroundedMockChatModel()
    reranker = HeuristicReranker()
    retriever = InMemoryHybridRetriever(embeddings=embeddings, rrf_k=settings.rrf_k)
    retriever.upsert_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        chat_model=chat_model,
        reranker=reranker,
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    documents_payload: list[dict[str, Any]] = []
    chunks_payload: list[dict[str, Any]] = []

    for doc in documents:
        drafts = chunk_markdown(
            title=doc.title,
            body=doc.body,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        documents_payload.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_path": doc.source_path,
                "category": doc.category,
                "acl_tags": list(doc.acl_tags),
                "content_hash": doc.content_hash,
                "version": 1,
                "chunk_count": len(drafts),
                "metadata": doc.metadata,
                "updated_at": generated_at,
            }
        )
        for draft in drafts:
            embed_stems = [
                stem_token(tok)
                for tok in extract_raw_tokens(draft.embedding_text)
                if (len(tok) >= 2 or tok.isdigit()) and tok not in STOPWORDS
            ]
            chunks_payload.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "chunk_index": draft.chunk_index,
                    "citation_id": f"{doc.doc_id}#{draft.chunk_index}",
                    "section_path": draft.section_path,
                    "content": draft.content,
                    "category": doc.category,
                    "acl_tags": list(doc.acl_tags),
                    "term_counts": dict(Counter(extract_salient_tokens(draft.content))),
                    "section_terms": sorted(set(extract_salient_tokens(draft.section_path))),
                    "embed_terms": dict(Counter(embed_stems)),
                    "concepts": sorted(canonical_concepts(draft.embedding_text)),
                }
            )

    eval_payload = run_comparison(pipeline, dataset_path, top_k=top_k, session=None)
    eval_runs_compact: list[dict[str, Any]] = []
    for run in eval_payload["runs"]:
        eval_runs_compact.append(
            {
                "id": run["id"],
                "run_group_id": run["run_group_id"],
                "mode": run["mode"],
                "rerank_enabled": bool(run["rerank_enabled"]),
                "dataset_path": run["dataset_path"],
                "dataset_size": int(run["dataset_size"]),
                "top_k": int(run["top_k"]),
                "llm_provider": run["llm_provider"],
                "embedding_provider": run["embedding_provider"],
                "hit_at_k": float(run["hit_at_k"]),
                "recall_at_k": float(run["recall_at_k"]),
                "mrr": float(run["mrr"]),
                "citation_validity": float(run["citation_validity"]),
                "fact_recall": float(run.get("fact_recall", 0.0)),
                "abstention_accuracy": float(run["abstention_accuracy"]),
                "p50_latency_ms": float(run["p50_latency_ms"]),
                "p95_latency_ms": float(run["p95_latency_ms"]),
                "created_at": generated_at,
            }
        )

    seed_traces = _build_seed_traces(pipeline, created_at=generated_at)

    snapshot = {
        "meta": {
            "mode": "static_demo",
            "app_name": settings.app_name,
            "database_connected": True,
            "schema_ready": True,
            "document_count": len(documents_payload),
            "chunk_count": len(chunks_payload),
            "llm_provider": "mock",
            "llm_model": settings.active_llm_model,
            "embedding_provider": "mock",
            "embedding_model": settings.active_embedding_model,
            "reranker_provider": "heuristic",
            "rrf_k": settings.rrf_k,
            "max_retries": settings.max_query_retries,
            "generated_at": generated_at,
        },
        "documents": documents_payload,
        "chunks": chunks_payload,
        "lexicon": {
            "stopwords": sorted(STOPWORDS),
            "brand_noise_words": sorted(BRAND_NOISE_WORDS),
            "concept_groups": {k: list(v) for k, v in CONCEPT_GROUPS.items()},
            "zh_term_bridges": {k: list(v) for k, v in ZH_TERM_BRIDGES.items()},
            "zh_followup_prefixes": list(ZH_FOLLOWUP_PREFIXES),
            "zh_followup_pronouns": list(ZH_FOLLOWUP_PRONOUNS),
        },
        "chunk_zh_summaries": {cid: list(lines) for cid, lines in CHUNK_ZH_SUMMARIES.items()},
        "eval_latest": {
            "run_group_id": eval_payload["run_group_id"],
            "runs": eval_runs_compact,
        },
        "seed_traces": seed_traces,
    }

    static_dir = output_dir / "static"
    data_dir = output_dir / "demo-data"
    static_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename in STATIC_FILES:
        src = WEB_DIR / filename
        if not src.exists():
            raise FileNotFoundError(f"Required web asset missing: {src}")
        shutil.copy2(src, static_dir / filename)

    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    (output_dir / "index.html").write_text(_transform_index_html(index_html), encoding="utf-8")
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")

    snapshot_path = data_dir / "snapshot.json"
    snapshot_text = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    snapshot_path.write_text(snapshot_text, encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "document_count": len(documents_payload),
        "chunk_count": len(chunks_payload),
        "eval_modes": [run["mode"] for run in eval_runs_compact],
        "seed_trace_count": len(seed_traces),
        "snapshot_bytes": snapshot_path.stat().st_size,
    }
