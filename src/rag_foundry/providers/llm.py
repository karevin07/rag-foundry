"""Switchable chat model providers implementing langchain_core.language_models.BaseChatModel."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_foundry.config import Settings
from rag_foundry.providers.text_features import (
    canonical_concepts,
    expand_query_terms,
    extract_config_keys,
    extract_identifiers,
    extract_salient_tokens,
    is_followup_query,
)

_CHUNK_BLOCK_RE = re.compile(
    r"--- CHUNK \[([a-zA-Z0-9][a-zA-Z0-9._-]*#\d+)\]"
    r"(?: \(vec=([0-9.]+), fts=([0-9.]+), rrf=([0-9.]+)(?:, rerank=([0-9.]+))?\))? ---\n"
    r"(.*?)\n--- END CHUNK ---",
    re.DOTALL,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_FACT_SIGNAL_RE = re.compile(r"(?:\d|%|\$=|=\s*\S|\$[0-9]|[A-Z]{2,}-[A-Z0-9]+|[a-z]+_[a-z]+)")
_SECTION_LINE_RE = re.compile(r"^Section:\s*(.*)$", re.IGNORECASE)
_HISTORY_SECTION_RE = re.compile(r"HISTORY:\n(.*?)\n\nQUERY:", re.DOTALL)


@dataclass
class _EvidenceBlock:
    citation_id: str
    doc_id: str
    vec_score: float
    fts_score: float
    rrf_score: float
    rerank_score: float
    section: str
    body: str

    @property
    def full_text(self) -> str:
        return f"{self.section}\n{self.body}".strip() if self.section else self.body


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _extract_field(text: str, label: str) -> str:
    pattern = re.compile(rf"^{re.escape(label)}:\s*(.+)$", re.MULTILINE)
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _split_section_and_body(raw_block: str) -> tuple[str, str]:
    """Separate the formatted 'Section: ...' header line from actual evidence body lines."""
    lines = raw_block.strip().splitlines()
    if lines:
        sec_match = _SECTION_LINE_RE.match(lines[0].strip())
        if sec_match:
            section = sec_match.group(1).strip()
            body = "\n".join(lines[1:]).strip()
            return section, body
    return "", raw_block.strip()


def _parse_evidence_blocks(text: str) -> list[_EvidenceBlock]:
    blocks: list[_EvidenceBlock] = []
    for match in _CHUNK_BLOCK_RE.finditer(text):
        citation_id = match.group(1)
        doc_id = citation_id.split("#", maxsplit=1)[0]
        section, body = _split_section_and_body(match.group(6))
        blocks.append(
            _EvidenceBlock(
                citation_id=citation_id,
                doc_id=doc_id,
                vec_score=float(match.group(2) or 0.0),
                fts_score=float(match.group(3) or 0.0),
                rrf_score=float(match.group(4) or 0.0),
                rerank_score=float(match.group(5) or 0.0),
                section=section,
                body=body,
            )
        )
    return blocks


def _concept_coverage(
    query: str, blocks: list[_EvidenceBlock]
) -> tuple[float, int, int, list[str]]:
    """Compute distinct substantive query term/concept coverage across retrieved blocks."""
    query_terms = list(dict.fromkeys(extract_salient_tokens(query, drop_brand_noise=True)))
    if not query_terms:
        return 0.0, 0, 0, []

    combined_text = "\n".join(block.full_text for block in blocks)
    evidence_stems = set(extract_salient_tokens(combined_text, drop_brand_noise=False))
    evidence_concepts = canonical_concepts(combined_text)

    matched: list[str] = []
    for term in query_terms:
        term_concepts = canonical_concepts(term)
        if term in evidence_stems or (term_concepts and (term_concepts & evidence_concepts)):
            matched.append(term)

    coverage = len(matched) / len(query_terms)
    return coverage, len(matched), len(query_terms), matched


def _contextualize_query_offline(query: str, history_block: str) -> str:
    """Rewrite pronoun-heavy follow-up queries using the most recent user turn."""
    if not history_block or not is_followup_query(query):
        return query

    user_turns: list[str] = []
    for line in history_block.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("user:"):
            user_turns.append(stripped[5:].strip())
    if not user_turns:
        return query

    last_user_query = user_turns[-1]
    prior_ids = extract_identifiers(last_user_query)
    prior_keys = extract_config_keys(last_user_query)
    prior_terms = extract_salient_tokens(last_user_query, drop_brand_noise=True)

    current_terms = set(extract_salient_tokens(query, drop_brand_noise=True))
    anchors: list[str] = []
    for item in [*prior_ids, *prior_keys, *prior_terms]:
        norm = item.lower()
        if norm not in current_terms and norm not in anchors:
            anchors.append(norm)
        if len(anchors) >= 4:
            break

    if not anchors:
        return query
    return f"{' '.join(anchors)} {query}".strip()


def _clean_candidate_line(raw_part: str) -> str | None:
    """Normalize a candidate evidence line and reject headers/fences/comments."""
    stripped = raw_part.strip()
    if not stripped:
        return None
    if _SECTION_LINE_RE.match(stripped):
        return None
    if stripped.startswith("```") or stripped.startswith("~~~"):
        return None
    if stripped.startswith("-- "):
        return None
    if stripped.startswith("# ") and not re.search(r"\d|=", stripped):
        return None
    if stripped.startswith("|") and set(stripped.replace("|", "").replace(" ", "")) <= {"-", ":"}:
        return None

    cleaned = re.sub(r"^\s*[-*]\s+", "", stripped).strip()
    cleaned = re.sub(r"^\s*#+\s+", "", cleaned).strip()
    # Convert markdown table data rows into readable comma-separated text.
    if cleaned.startswith("|") and cleaned.endswith("|"):
        cells = [cell.strip() for cell in cleaned.strip("|").split("|") if cell.strip()]
        if len(cells) < 2:
            return None
        cleaned = " — ".join(cells)

    if len(cleaned) < 18:
        return None
    return cleaned


class GroundedMockChatModel(BaseChatModel):
    """Deterministic offline chat model that contextualizes, grades, reranks, and cites."""

    model_name: str = "grounded-mock-v1"

    @property
    def _llm_type(self) -> str:
        return "rag-foundry-grounded-mock"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def _handle_analyze(self, human_text: str) -> str:
        query = _extract_field(human_text, "QUERY") or human_text.strip()
        history_match = _HISTORY_SECTION_RE.search(human_text)
        history_block = history_match.group(1).strip() if history_match else ""
        standalone_query = _contextualize_query_offline(query, history_block)

        terms = extract_salient_tokens(standalone_query, drop_brand_noise=True)
        lowered = standalone_query.lower()
        multi_doc_expected = any(
            cue in lowered for cue in (" and ", "both", "together", "compare", "combine", "across")
        )
        intent = "multi_doc_synthesis" if multi_doc_expected else "fact_lookup"
        if any(cue in lowered for cue in ("error", "incident", "nim-err-", "inc-", "nim-sch-")):
            intent = "troubleshooting"
        return json.dumps(
            {
                "intent": intent,
                "key_terms": terms[:12],
                "multi_doc_expected": multi_doc_expected,
                "normalized_query": " ".join(terms[:14]) or standalone_query,
                "standalone_query": standalone_query,
            }
        )

    def _handle_grade(self, human_text: str) -> str:
        query = _extract_field(human_text, "QUERY")
        blocks = _parse_evidence_blocks(human_text)
        if not blocks:
            return json.dumps(
                {
                    "sufficient": False,
                    "coverage": 0.0,
                    "reason": "No accessible chunks matched the query and ACL filter.",
                }
            )

        coverage, matched_count, total_terms, matched_terms = _concept_coverage(query, blocks)
        best_chunk_cov = 0.0
        best_chunk_matched: list[str] = []
        best_chunk_count = 0
        for block in blocks:
            b_cov, b_cnt, _b_tot, b_terms = _concept_coverage(query, [block])
            if b_cov > best_chunk_cov:
                best_chunk_cov = b_cov
                best_chunk_count = b_cnt
                best_chunk_matched = b_terms

        max_vec = max(block.vec_score for block in blocks)
        max_fts = max(block.fts_score for block in blocks)
        max_rerank = max(block.rerank_score for block in blocks)
        signal_ok = (max_vec >= 0.22) if max_vec > 0.0 else (max_fts >= 0.05)

        query_ids = extract_identifiers(query)
        combined_upper = "\n".join(b.full_text for b in blocks).upper()
        id_missing = bool(query_ids) and not any(qid in combined_upper for qid in query_ids)

        if id_missing:
            sufficient = False
            reason = f"Exact identifier {query_ids[0]} was not found in retrieved evidence."
        elif not signal_ok:
            sufficient = False
            reason = (
                f"Low retrieval signal (max_vec={max_vec:.3f}, max_fts={max_fts:.3f}); "
                "refusing weak match."
            )
        elif total_terms <= 2:
            sufficient = best_chunk_cov >= 0.5 and best_chunk_count >= 1
            reason = (
                f"Grounded {best_chunk_count}/{total_terms} substantive terms in best chunk "
                f"({best_chunk_matched})."
                if sufficient
                else f"Insufficient term grounding ({best_chunk_count}/{total_terms})."
            )
        else:
            rerank_boosted = max_rerank >= 0.48 and best_chunk_cov >= 0.35 and best_chunk_count >= 3
            sufficient = (best_chunk_cov >= 0.50 and best_chunk_count >= 2) or rerank_boosted
            reason = (
                f"Best chunk grounds {best_chunk_count}/{total_terms} substantive terms "
                f"(best_chunk_cov={best_chunk_cov:.2f}, total_cov={coverage:.2f})."
                if sufficient
                else (
                    f"No single chunk grounds sufficient evidence "
                    f"(best={best_chunk_count}/{total_terms}, cov={best_chunk_cov:.2f}, "
                    f"all={matched_count}/{total_terms})."
                )
            )

        return json.dumps(
            {
                "sufficient": sufficient,
                "coverage": round(best_chunk_cov, 4),
                "matched_terms": best_chunk_matched or matched_terms,
                "reason": reason,
            }
        )

    def _handle_rewrite(self, human_text: str) -> str:
        query = _extract_field(human_text, "QUERY") or human_text.strip()
        expanded = expand_query_terms(query, max_terms=10)
        return " ".join(expanded) if expanded else query

    def _handle_rerank(self, human_text: str) -> str:
        query = _extract_field(human_text, "QUERY")
        blocks = _parse_evidence_blocks(human_text)
        scores: list[dict[str, Any]] = []
        for block in blocks:
            cov, _cnt, _tot, _terms = _concept_coverage(query, [block])
            scores.append({"citation_id": block.citation_id, "score": round(cov, 4)})
        return json.dumps({"scores": scores})

    def _handle_generate(self, human_text: str) -> str:
        query = _extract_field(human_text, "QUERY")
        blocks = _parse_evidence_blocks(human_text)
        if not blocks:
            return "No supporting documents were retrieved for this request."

        query_terms = {
            t for t in extract_salient_tokens(query, drop_brand_noise=True) if len(t) >= 2
        }
        query_concepts = canonical_concepts(query)
        query_ids = extract_identifiers(query)
        query_keys = set(extract_config_keys(query))
        query_acronyms = set(re.findall(r"\b[A-Z]{2,6}\b", query))
        short_params = set(re.findall(r"\b([a-z])\s+(?:and|or|values|=)\b", query.lower()))
        wants_code = any(cue in query.lower() for cue in ("command", "cli", "sql", "syntax"))

        candidates: list[tuple[float, str, str, str]] = []
        seen_lines: set[str] = set()

        for block_rank, block in enumerate(blocks):
            in_code_fence = False
            for raw_line in block.body.splitlines():
                stripped_line = raw_line.strip()
                if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                    in_code_fence = not in_code_fence
                    continue
                parts = [raw_line] if in_code_fence else _SENTENCE_SPLIT_RE.split(raw_line)
                for part in parts:
                    cleaned = _clean_candidate_line(part)
                    if cleaned is None or cleaned in seen_lines:
                        continue
                    seen_lines.add(cleaned)

                    part_terms = set(extract_salient_tokens(cleaned, drop_brand_noise=True))
                    part_concepts = canonical_concepts(cleaned)
                    term_hits = len(query_terms & part_terms)
                    concept_hits = len(query_concepts & part_concepts)
                    id_bonus = 2.8 if any(qid in cleaned.upper() for qid in query_ids) else 0.0
                    key_bonus = 1.6 * sum(1 for key in query_keys if key in cleaned.lower())
                    acronym_bonus = 1.6 * sum(
                        1 for acr in query_acronyms if re.search(rf"\b{re.escape(acr)}\b", cleaned)
                    )
                    param_bonus = (
                        1.8
                        if any(
                            re.search(rf"\b{re.escape(p)}\s*=", cleaned.lower())
                            for p in short_params
                        )
                        else 0.0
                    )
                    if (
                        term_hits == 0
                        and concept_hits == 0
                        and id_bonus == 0.0
                        and key_bonus == 0.0
                        and acronym_bonus == 0.0
                        and param_bonus == 0.0
                    ):
                        continue

                    fact_bonus = 0.85 if _FACT_SIGNAL_RE.search(cleaned) else 0.0
                    code_penalty = -0.95 if (in_code_fence and not wants_code) else 0.0
                    rank_bonus = max(0.0, 0.70 - block_rank * 0.12)
                    score = (
                        term_hits * 1.3
                        + concept_hits * 0.85
                        + id_bonus
                        + key_bonus
                        + acronym_bonus
                        + param_bonus
                        + fact_bonus
                        + code_penalty
                        + rank_bonus
                    )
                    candidates.append((score, block.doc_id, block.citation_id, cleaned))

        candidates.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, str, str]] = []
        used_docs: set[str] = set()
        top_score = candidates[0][0] if candidates else 0.0
        # First pass: encourage multi-document coverage only for strong secondary matches.
        for score, doc_id, citation_id, text in candidates:
            if doc_id in used_docs:
                continue
            if selected and score < top_score * 0.55:
                continue
            selected.append((doc_id, citation_id, text))
            used_docs.add(doc_id)
            if len(selected) >= 3:
                break

        # Second pass: fill up to 6 statements with remaining highest-scoring facts.
        if len(selected) < 6:
            selected_texts = {item[2] for item in selected}
            for _score, doc_id, citation_id, text in candidates:
                if text in selected_texts:
                    continue
                selected.append((doc_id, citation_id, text))
                selected_texts.add(text)
                if len(selected) >= 6:
                    break

        if not selected:
            first_block = blocks[0]
            fallback = ""
            for raw_line in first_block.body.splitlines():
                candidate = _clean_candidate_line(raw_line)
                if candidate is not None:
                    fallback = candidate[:260]
                    break
            if not fallback:
                fallback = first_block.body.strip()[:260]
            return (
                f"Based on the retrieved documentation:\n- {fallback} [{first_block.citation_id}]"
            )

        lines = ["Based on the retrieved Nimbus documentation:"]
        for _doc_id, citation_id, sentence in selected:
            compact = sentence.rstrip(".")
            lines.append(f"- {compact}. [{citation_id}]")
        return "\n".join(lines)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = ""
        human_text = ""
        for msg in messages:
            content = str(msg.content)
            if msg.type == "system":
                system_text = content
            else:
                human_text = content

        if "[TASK:ANALYZE]" in system_text:
            output = self._handle_analyze(human_text)
        elif "[TASK:GRADE]" in system_text:
            output = self._handle_grade(human_text)
        elif "[TASK:REWRITE]" in system_text:
            output = self._handle_rewrite(human_text)
        elif "[TASK:RERANK]" in system_text:
            output = self._handle_rerank(human_text)
        else:
            output = self._handle_generate(human_text)

        prompt_tokens = _estimate_tokens(system_text) + _estimate_tokens(human_text)
        completion_tokens = _estimate_tokens(output)
        message = AIMessage(
            content=output,
            usage_metadata={
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the configured chat model provider."""
    if settings.llm_provider == "mock":
        return GroundedMockChatModel()

    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            openai_api_key=settings.openai_api_key,
            temperature=0,
        )

    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
