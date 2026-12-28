"""Pure retrieval, grounding, abstention, and latency metric functions."""

from __future__ import annotations

import math


def _dedupe_preserve_order(doc_ids: list[str]) -> list[str]:
    seen: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def hit_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Return 1.0 if at least one expected document appears in the top-K retrieved docs."""
    if not expected_doc_ids:
        return 1.0
    top_docs = set(retrieved_doc_ids[:k])
    return 1.0 if (top_docs & set(expected_doc_ids)) else 0.0


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Return fraction of unique expected documents retrieved within the top-K docs."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    top_docs = set(retrieved_doc_ids[:k])
    return len(expected & top_docs) / len(expected)


def mrr_score(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Return reciprocal rank of the first relevant unique document within top-K."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    unique_ranked = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    for rank, doc_id in enumerate(unique_ranked, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def abstention_accuracy(pairs: list[tuple[bool, bool]]) -> float:
    """Compute fraction of (expected_abstain, actual_abstain) predictions matching."""
    if not pairs:
        return 1.0
    matches = sum(1 for expected, actual in pairs if expected == actual)
    return matches / len(pairs)


def fact_recall(answer: str, expected_facts: list[str], *, abstained: bool = False) -> float:
    """Return fraction of expected factual substrings present in a non-abstained answer."""
    if not expected_facts:
        return 1.0
    if abstained or not answer:
        return 0.0
    haystack = answer.lower()
    hits = sum(1 for fact in expected_facts if str(fact).lower() in haystack)
    return hits / len(expected_facts)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a list of numeric latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 3)
