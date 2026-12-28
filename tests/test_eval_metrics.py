"""Unit tests for evaluation metrics and 4-mode golden dataset execution."""

from pathlib import Path

from rag_foundry.eval.metrics import (
    abstention_accuracy,
    fact_recall,
    hit_at_k,
    mrr_score,
    percentile,
    recall_at_k,
)
from rag_foundry.eval.runner import load_golden_dataset, run_comparison
from rag_foundry.graph.workflow import RAGPipeline

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "eval" / "golden_dataset.json"


def test_metric_functions() -> None:
    retrieved = ["doc-x", "doc-a", "doc-a", "doc-b"]
    expected = ["doc-a", "doc-b"]

    assert hit_at_k(retrieved, expected, 2) == 1.0
    assert hit_at_k(retrieved, expected, 1) == 0.0
    assert recall_at_k(retrieved, expected, 2) == 0.5
    assert recall_at_k(retrieved, expected, 4) == 1.0
    assert mrr_score(retrieved, expected, 4) == 0.5
    assert abstention_accuracy([(True, True), (False, False), (True, False)]) == 2 / 3
    assert fact_recall("HNSW sets m = 16 and ef_search = 100.", ["m = 16", "100"]) == 1.0
    assert fact_recall("Only m = 16 mentioned.", ["m = 16", "100"]) == 0.5
    assert fact_recall("Cannot answer", ["m = 16"], abstained=True) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0


def test_golden_dataset_offline_four_mode_comparison(memory_pipeline: RAGPipeline) -> None:
    dataset = load_golden_dataset(GOLDEN_PATH)
    assert len(dataset) >= 25

    comparison = run_comparison(memory_pipeline, GOLDEN_PATH, top_k=5)
    runs = {r["mode"]: r for r in comparison["runs"]}
    assert set(runs) == {"vector_only", "fts_only", "hybrid_rrf", "hybrid_rrf_rerank"}

    hybrid_rr = runs["hybrid_rrf_rerank"]
    assert hybrid_rr["rerank_enabled"] is True
    assert hybrid_rr["hit_at_k"] >= 0.90
    assert hybrid_rr["recall_at_k"] >= 0.85
    assert hybrid_rr["citation_validity"] >= 0.95
    assert hybrid_rr["fact_recall"] >= 0.75
    assert hybrid_rr["abstention_accuracy"] >= 0.90
