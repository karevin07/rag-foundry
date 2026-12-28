"""Automated evaluation metrics and comparison runner."""

from rag_foundry.eval.metrics import (
    abstention_accuracy,
    fact_recall,
    hit_at_k,
    mrr_score,
    percentile,
    recall_at_k,
)
from rag_foundry.eval.runner import (
    format_comparison_table,
    load_golden_dataset,
    run_comparison,
    run_evaluation,
)

__all__ = [
    "abstention_accuracy",
    "fact_recall",
    "format_comparison_table",
    "hit_at_k",
    "load_golden_dataset",
    "mrr_score",
    "percentile",
    "recall_at_k",
    "run_comparison",
    "run_evaluation",
]
