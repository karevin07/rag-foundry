"""Pluggable rerankers combining exact-match, concept, phrase, section, and RRF signals."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from rag_foundry.config import Settings
from rag_foundry.providers.text_features import (
    canonical_concepts,
    extract_bigrams,
    extract_config_keys,
    extract_identifiers,
    extract_salient_tokens,
)
from rag_foundry.retrieval.types import RetrievedChunk

_NUMERIC_FACT_RE = re.compile(r"(?:\d+|%|\$=|=\s*\S|\$[0-9])")


class Reranker(Protocol):
    """Protocol implemented by heuristic, LLM, and no-op rerankers."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score and re-order candidate chunks, returning top_k."""
        ...


class NoOpReranker:
    """Pass-through reranker when reranking is disabled."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        return list(chunks[:top_k])


class HeuristicReranker:
    """Deterministic offline reranker fusing lexical precision, concepts, and RRF priors."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        query_terms = list(dict.fromkeys(extract_salient_tokens(query, drop_brand_noise=True)))
        query_term_set = set(query_terms)
        query_concepts = canonical_concepts(query)
        query_ids = extract_identifiers(query)
        query_keys = extract_config_keys(query)
        query_bigrams = extract_bigrams(extract_salient_tokens(query, drop_brand_noise=True))

        max_rrf = max((chunk.rrf_score for chunk in chunks), default=0.0)
        wants_value = bool(
            re.search(
                r"\b(?:what|how much|how many|threshold|limit|ttl|rto|rpo|cost|rate|budget)\b",
                query.lower(),
            )
        )

        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            full_text = f"{chunk.title} {chunk.section_path}\n{chunk.content}"
            full_upper = full_text.upper()
            full_lower = full_text.lower()

            chunk_tokens = extract_salient_tokens(full_text, drop_brand_noise=False)
            chunk_term_set = set(chunk_tokens)
            chunk_concepts = canonical_concepts(full_text)
            chunk_bigrams = extract_bigrams(chunk_tokens)

            section_text = f"{chunk.title} {chunk.section_path}"
            section_terms = set(extract_salient_tokens(section_text, drop_brand_noise=True))
            section_concepts = canonical_concepts(section_text)

            term_cov = len(query_term_set & chunk_term_set) / max(1, len(query_term_set))
            concept_cov = (
                len(query_concepts & chunk_concepts) / len(query_concepts)
                if query_concepts
                else term_cov
            )
            section_term_cov = len(query_term_set & section_terms) / max(1, len(query_term_set))
            section_concept_cov = (
                len(query_concepts & section_concepts) / len(query_concepts)
                if query_concepts
                else 0.0
            )
            section_cov = max(section_term_cov, section_concept_cov * 0.85)

            exact_hits = sum(1 for qid in query_ids if qid in full_upper)
            key_hits = sum(1 for key in query_keys if key in full_lower)
            exact_bonus = min(0.35, exact_hits * 0.22 + key_hits * 0.14)

            bigram_bonus = 0.0
            if query_bigrams:
                bigram_hits = len(query_bigrams & chunk_bigrams)
                bigram_bonus = min(0.18, (bigram_hits / len(query_bigrams)) * 0.24)

            rrf_prior = (chunk.rrf_score / max_rrf) if max_rrf > 0.0 else 0.0
            fact_bonus = 0.04 if (wants_value and _NUMERIC_FACT_RE.search(chunk.content)) else 0.0

            raw_score = (
                0.26 * term_cov
                + 0.16 * concept_cov
                + 0.14 * section_cov
                + 0.18 * rrf_prior
                + exact_bonus
                + bigram_bonus
                + fact_bonus
            )
            clamped = round(max(0.0, min(1.0, raw_score)), 6)
            scored.append(replace(chunk, rerank_score=clamped))

        scored.sort(
            key=lambda item: (item.rerank_score, item.rrf_score, item.vector_score, item.fts_score),
            reverse=True,
        )
        # Apply gentle MMR-style per-document diversity penalty when selecting top_k
        # so multi-document synthesis queries are not crowded out by one document.
        selected: list[RetrievedChunk] = []
        remaining = list(scored)
        doc_counts: dict[str, int] = {}
        while remaining and len(selected) < top_k:
            best_idx = max(
                range(len(remaining)),
                key=lambda i: (
                    remaining[i].rerank_score
                    - 0.14 * max(0, doc_counts.get(remaining[i].doc_id, 0) - 1),
                    remaining[i].rrf_score,
                    remaining[i].vector_score,
                ),
            )
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            doc_counts[chosen.doc_id] = doc_counts.get(chosen.doc_id, 0) + 1
        return selected


def _extract_scores_json(raw: str) -> dict[str, float]:
    """Parse LLM reranker JSON payload into {citation_id: score}."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in reranker output.")
    payload = json.loads(text[start : end + 1])
    rows = payload.get("scores")
    if not isinstance(rows, list):
        raise ValueError("Missing 'scores' list in reranker output.")
    parsed: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("citation_id") or "").strip()
        val = row.get("score")
        if cid and isinstance(val, (int, float)):
            parsed[cid] = max(0.0, min(1.0, float(val)))
    if not parsed:
        raise ValueError("Reranker returned no usable numeric scores.")
    return parsed


class LLMReranker:
    """Optional LLM listwise reranker with automatic fallback to HeuristicReranker."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        fallback: Reranker | None = None,
    ) -> None:
        self._chat_model = chat_model
        self._fallback = fallback or HeuristicReranker()

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        blocks: list[str] = []
        for chunk in chunks:
            blocks.append(
                f"--- CHUNK [{chunk.citation_id}] "
                f"(vec={chunk.vector_score:.4f}, fts={chunk.fts_score:.4f}, "
                f"rrf={chunk.rrf_score:.4f}) ---\n"
                f"Section: {chunk.section_path}\n"
                f"{chunk.content[:600]}\n"
                f"--- END CHUNK ---"
            )
        prompt = f"QUERY: {query}\n\n" + "\n\n".join(blocks)

        try:
            response = self._chat_model.invoke(
                [
                    SystemMessage(
                        content=(
                            "[TASK:RERANK] Score each chunk's relevance to the QUERY from 0.0 to "
                            '1.0. Respond ONLY with JSON: {"scores": [{"citation_id": "...", '
                            '"score": 0.9}]}.'
                        )
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            scores = _extract_scores_json(str(response.content))
        except Exception:
            return self._fallback.rerank(query, chunks, top_k=top_k)

        heuristic_baseline = {
            item.citation_id: item.rerank_score
            for item in self._fallback.rerank(query, chunks, top_k=len(chunks))
        }
        reranked: list[RetrievedChunk] = []
        for chunk in chunks:
            llm_score = scores.get(chunk.citation_id)
            base_score = heuristic_baseline.get(chunk.citation_id, 0.0)
            blended = (
                round(0.7 * llm_score + 0.3 * base_score, 6)
                if llm_score is not None
                else base_score
            )
            reranked.append(replace(chunk, rerank_score=blended))

        reranked.sort(
            key=lambda item: (item.rerank_score, item.rrf_score, item.vector_score, item.fts_score),
            reverse=True,
        )
        return reranked[:top_k]


def build_reranker(
    settings: Settings,
    chat_model: BaseChatModel | None = None,
) -> Reranker:
    """Instantiate the configured reranker strategy."""
    if settings.reranker_provider == "none":
        return NoOpReranker()
    if settings.reranker_provider == "llm":
        if chat_model is None:
            raise ValueError("chat_model is required when RERANKER_PROVIDER=llm")
        return LLMReranker(chat_model=chat_model, fallback=HeuristicReranker())
    return HeuristicReranker()


__all__: Any = [
    "HeuristicReranker",
    "LLMReranker",
    "NoOpReranker",
    "Reranker",
    "build_reranker",
]
