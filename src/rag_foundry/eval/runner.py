"""Evaluation runner comparing vector_only, fts_only, hybrid_rrf, and hybrid_rrf_rerank."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.orm import Session

from rag_foundry.db.models import EvalRun
from rag_foundry.eval.metrics import (
    abstention_accuracy,
    fact_recall,
    hit_at_k,
    mrr_score,
    percentile,
    recall_at_k,
)
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.retrieval.reranker import HeuristicReranker, NoOpReranker
from rag_foundry.retrieval.types import RetrievalMode

EvalModeName = Literal["vector_only", "fts_only", "hybrid_rrf", "hybrid_rrf_rerank"]

COMPARISON_CONFIGS: tuple[tuple[EvalModeName, RetrievalMode, bool], ...] = (
    ("vector_only", "vector_only", False),
    ("fts_only", "fts_only", False),
    ("hybrid_rrf", "hybrid_rrf", False),
    ("hybrid_rrf_rerank", "hybrid_rrf", True),
)

_MODE_LOOKUP: dict[str, tuple[RetrievalMode, bool]] = {
    label: (retrieval_mode, rerank_flag)
    for label, retrieval_mode, rerank_flag in COMPARISON_CONFIGS
}


def load_golden_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """Load and validate the JSON golden evaluation dataset."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Golden dataset must be a non-empty JSON list: {dataset_path}")
    return raw


def _pipeline_for_rerank(pipeline: RAGPipeline, enable_rerank: bool) -> RAGPipeline:
    """Ensure reranked eval mode always runs with a real reranker even if default is none."""
    if enable_rerank and isinstance(pipeline.reranker, NoOpReranker):
        return RAGPipeline(
            settings=pipeline.settings.model_copy(update={"reranker_provider": "heuristic"}),
            retriever=pipeline.retriever,
            chat_model=pipeline.chat_model,
            reranker=HeuristicReranker(),
        )
    return pipeline


def run_evaluation(
    pipeline: RAGPipeline,
    dataset_path: Path,
    *,
    mode: EvalModeName = "hybrid_rrf_rerank",
    top_k: int = 5,
    session: Session | None = None,
    run_group_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate the RAG pipeline over the golden dataset for one retrieval/rerank config."""
    if mode not in _MODE_LOOKUP:
        raise ValueError(f"Unsupported eval mode: {mode}")
    retrieval_mode, enable_rerank = _MODE_LOOKUP[mode]
    active_pipeline = _pipeline_for_rerank(pipeline, enable_rerank)

    items = load_golden_dataset(dataset_path)
    group_id = run_group_id or str(uuid.uuid4())
    run_id = str(uuid.uuid4())

    hit_scores: list[float] = []
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    citation_scores: list[float] = []
    fact_scores: list[float] = []
    abstain_pairs: list[tuple[bool, bool]] = []
    latencies: list[float] = []
    case_results: list[dict[str, Any]] = []

    for item in items:
        expected_docs = list(item.get("expected_doc_ids", []))
        expected_facts = list(item.get("expected_facts", []))
        should_abstain = bool(item.get("should_abstain", False))
        acl_tags = list(item.get("acl_tags", ["public"]))
        category = item.get("category")
        chat_history = item.get("chat_history")

        output = active_pipeline.run(
            str(item["query"]),
            mode=retrieval_mode,
            category=category,
            acl_tags=acl_tags,
            top_k=top_k,
            chat_history=chat_history,
            enable_rerank=enable_rerank,
        )
        retrieved_docs = [chunk["doc_id"] for chunk in output["retrieved_chunks"]]
        actual_abstained = bool(output["abstained"])
        abstain_pairs.append((should_abstain, actual_abstained))
        latencies.append(float(output["total_latency_ms"]))

        item_hit: float | None = None
        item_recall: float | None = None
        item_mrr: float | None = None
        item_fact_recall: float | None = None

        if not should_abstain:
            item_hit = hit_at_k(retrieved_docs, expected_docs, top_k)
            item_recall = recall_at_k(retrieved_docs, expected_docs, top_k)
            item_mrr = mrr_score(retrieved_docs, expected_docs, top_k)
            hit_scores.append(item_hit)
            recall_scores.append(item_recall)
            mrr_scores.append(item_mrr)
            if not actual_abstained:
                citation_scores.append(float(output["citation_validity"]))
            else:
                citation_scores.append(0.0)
            if expected_facts:
                item_fact_recall = fact_recall(
                    output["answer"], expected_facts, abstained=actual_abstained
                )
                fact_scores.append(item_fact_recall)

        case_results.append(
            {
                "id": item.get("id"),
                "type": item.get("type", "general"),
                "should_abstain": should_abstain,
                "actual_abstained": actual_abstained,
                "expected_doc_ids": expected_docs,
                "retrieved_doc_ids": list(dict.fromkeys(retrieved_docs))[:top_k],
                "standalone_query": output.get("standalone_query"),
                "hit_at_k": item_hit,
                "recall_at_k": item_recall,
                "mrr": item_mrr,
                "fact_recall": item_fact_recall,
                "citation_validity": output["citation_validity"],
                "retry_count": output["retry_count"],
                "latency_ms": output["total_latency_ms"],
                "node_path": output["node_path"],
            }
        )

    avg_hit = round(sum(hit_scores) / len(hit_scores), 4) if hit_scores else 1.0
    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 1.0
    avg_mrr = round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 1.0
    avg_citation = round(sum(citation_scores) / len(citation_scores), 4) if citation_scores else 1.0
    avg_fact_recall = round(sum(fact_scores) / len(fact_scores), 4) if fact_scores else 1.0
    abstain_acc = round(abstention_accuracy(abstain_pairs), 4)
    p50_ms = percentile(latencies, 50)
    p95_ms = percentile(latencies, 95)

    summary: dict[str, Any] = {
        "id": run_id,
        "run_group_id": group_id,
        "mode": mode,
        "rerank_enabled": enable_rerank,
        "dataset_path": str(dataset_path.as_posix()),
        "dataset_size": len(items),
        "answerable_count": len(hit_scores),
        "abstain_expected_count": len(items) - len(hit_scores),
        "top_k": top_k,
        "llm_provider": active_pipeline.settings.llm_provider,
        "embedding_provider": active_pipeline.settings.embedding_provider,
        "hit_at_k": avg_hit,
        "recall_at_k": avg_recall,
        "mrr": avg_mrr,
        "citation_validity": avg_citation,
        "fact_recall": avg_fact_recall,
        "abstention_accuracy": abstain_acc,
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "cases": case_results,
    }

    if session is not None:
        record = EvalRun(
            id=run_id,
            run_group_id=group_id,
            mode=mode,
            rerank_enabled=enable_rerank,
            dataset_path=summary["dataset_path"],
            dataset_size=len(items),
            top_k=top_k,
            llm_provider=active_pipeline.settings.llm_provider,
            embedding_provider=active_pipeline.settings.embedding_provider,
            hit_at_k=avg_hit,
            recall_at_k=avg_recall,
            mrr=avg_mrr,
            citation_validity=avg_citation,
            fact_recall=avg_fact_recall,
            abstention_accuracy=abstain_acc,
            p50_latency_ms=p50_ms,
            p95_latency_ms=p95_ms,
            details={
                "answerable_count": summary["answerable_count"],
                "abstain_expected_count": summary["abstain_expected_count"],
                "cases": case_results,
            },
        )
        session.add(record)
        session.flush()

    return summary


def run_comparison(
    pipeline: RAGPipeline,
    dataset_path: Path,
    *,
    top_k: int = 5,
    session: Session | None = None,
) -> dict[str, Any]:
    """Compare vector_only, fts_only, hybrid_rrf, and hybrid_rrf_rerank under one run_group_id."""
    group_id = str(uuid.uuid4())
    runs: list[dict[str, Any]] = []
    for mode_label, _retrieval_mode, _rerank_flag in COMPARISON_CONFIGS:
        runs.append(
            run_evaluation(
                pipeline=pipeline,
                dataset_path=dataset_path,
                mode=mode_label,
                top_k=top_k,
                session=session,
                run_group_id=group_id,
            )
        )
    return {
        "run_group_id": group_id,
        "dataset_path": str(dataset_path.as_posix()),
        "top_k": top_k,
        "runs": runs,
    }


def format_comparison_table(runs: list[dict[str, Any]]) -> str:
    """Format evaluation summary rows as a clean Markdown table."""
    header = (
        "| Mode | Hit@K | Recall@K | MRR | Fact Recall | Citation Validity | "
        "Abstention Acc | P50 (ms) | P95 (ms) |"
    )
    divider = "|---|---|---|---|---|---|---|---|---|"
    rows = [header, divider]
    for run in runs:
        rows.append(
            f"| `{run['mode']}` | {run['hit_at_k']:.4f} | {run['recall_at_k']:.4f} | "
            f"{run['mrr']:.4f} | {run.get('fact_recall', 0.0):.4f} | "
            f"{run['citation_validity']:.4f} | {run['abstention_accuracy']:.4f} | "
            f"{run['p50_latency_ms']:.2f} | {run['p95_latency_ms']:.2f} |"
        )
    return "\n".join(rows)
