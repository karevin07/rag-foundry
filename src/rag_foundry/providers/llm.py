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
    contains_cjk,
    contextualize_followup_query,
    expand_query_terms,
    extract_config_keys,
    extract_identifiers,
    extract_salient_tokens,
)
from rag_foundry.providers.zh_summaries import CHUNK_ZH_SUMMARIES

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
_DEDUP_STRIP_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_WANTS_CODE_RE = re.compile(r"\b(?:command|cli|sql|syntax)\b", re.IGNORECASE)
_TRAILING_INCLUDING_RE = re.compile(r",?\s+including\s*[:：]\s*$", re.IGNORECASE)
_CODE_LINE_RE = re.compile(
    r"^(?:SET\s+LOCAL\b|WITH\s*\(|CREATE\s+(?:INDEX|TABLE)\b|ALTER\s+TABLE\b|"
    r"SELECT\s+|FROM\s+|WHERE\s+|ON\s+[a-zA-Z_]|USING\s+[a-zA-Z_]|"
    r"HTTP/\d\.\d\b|kafka-[a-z-]+|nimbus-[a-z-]+\s+\S|\{\s*\")",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+\.)\s+")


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
    """Rewrite pronoun-heavy EN/zh-TW follow-up queries using the most recent user turn."""
    return contextualize_followup_query(query, history_block)


def _starts_in_code_fence(lines: list[str]) -> bool:
    """Detect chunks whose overlap starts inside an unclosed fenced code block."""
    fences = [line.strip() for line in lines if line.strip().startswith(("```", "~~~"))]
    return len(fences) % 2 == 1 and fences[0] in ("```", "~~~")


def _normalize_sentence_ending(text: str, *, is_zh: bool = False) -> str:
    """Strip duplicate trailing punctuation and append a single appropriate sentence terminator."""
    cleaned = re.sub(r"[.;:,；：，\s]+$", "", text.strip())
    if not cleaned:
        return ""
    if is_zh:
        return cleaned if cleaned.endswith(("。", "！", "？")) else f"{cleaned}。"
    return cleaned if cleaned.endswith((".", "!", "?")) else f"{cleaned}."


def _dedup_key(text: str) -> str:
    """Build a normalized key to suppress near-duplicate sentences from chunk overlaps."""
    return _DEDUP_STRIP_RE.sub("", text.lower())


def _clean_candidate_line(raw_part: str, *, wants_code: bool = False) -> str | None:
    """Normalize a candidate evidence line and reject headers/fences/code fragments/lead-ins."""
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
    if not wants_code:
        if _CODE_LINE_RE.match(stripped):
            return None
        if stripped.endswith("\\"):
            return None

    cleaned = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", stripped).strip()
    cleaned = re.sub(r"^\s*#+\s+", "", cleaned).strip()
    # Convert markdown table data rows into readable dash-separated text, skipping plain headers.
    if cleaned.startswith("|") and cleaned.endswith("|"):
        cells = [cell.strip() for cell in cleaned.strip("|").split("|") if cell.strip()]
        if len(cells) < 2:
            return None
        if not any(marker in cleaned for marker in ("`", "**")) and not re.search(r"\d", cleaned):
            return None
        cleaned = " — ".join(cells)

    cleaned = _TRAILING_INCLUDING_RE.sub("", cleaned).strip()
    if cleaned.endswith((":", "：")):
        return None
    if cleaned.count("`") % 2 == 1:
        return None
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
        short_params.update(
            re.findall(r"(?<![a-z0-9])([a-z])\s*(?:與|和|及|跟|參數|數值|值)", query.lower())
        )
        is_zh = contains_cjk(query)
        wants_code = bool(_WANTS_CODE_RE.search(query)) or any(
            cue in query for cue in ("指令", "語法")
        )

        candidates: list[tuple[float, str, str, str]] = []
        seen_keys: set[str] = set()

        def score_candidate(
            cleaned: str, block_rank: int, *, rank_scale: float = 0.70, rank_step: float = 0.12
        ) -> float | None:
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
                if any(re.search(rf"\b{re.escape(p)}\s*=", cleaned.lower()) for p in short_params)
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
                return None
            fact_bonus = 0.85 if _FACT_SIGNAL_RE.search(cleaned) else 0.0
            rank_bonus = max(0.0, rank_scale - block_rank * rank_step)
            return (
                term_hits * 1.3
                + concept_hits * 0.85
                + id_bonus
                + key_bonus
                + acronym_bonus
                + param_bonus
                + fact_bonus
                + rank_bonus
            )

        for block_rank, block in enumerate(blocks):
            zh_summary_lines = CHUNK_ZH_SUMMARIES.get(block.citation_id) if is_zh else None
            if zh_summary_lines:
                for raw_summary in zh_summary_lines:
                    cleaned = raw_summary.strip()
                    if not cleaned or cleaned.endswith((":", "：")):
                        continue
                    key = _dedup_key(cleaned)
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    score = score_candidate(cleaned, block_rank, rank_scale=1.15, rank_step=0.22)
                    if score is not None:
                        candidates.append((score, block.doc_id, block.citation_id, cleaned))
                continue

            body_lines = block.body.splitlines()
            in_code_fence = _starts_in_code_fence(body_lines)
            for raw_line in body_lines:
                stripped_line = raw_line.strip()
                if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                    in_code_fence = not in_code_fence
                    continue
                if in_code_fence and not wants_code:
                    continue
                if in_code_fence or (_BULLET_LINE_RE.match(raw_line) and len(raw_line) <= 340):
                    parts = [raw_line]
                else:
                    parts = _SENTENCE_SPLIT_RE.split(raw_line)
                for part in parts:
                    cleaned = _clean_candidate_line(part, wants_code=wants_code)
                    if cleaned is None:
                        continue
                    key = _dedup_key(cleaned)
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    score = score_candidate(cleaned, block_rank)
                    if score is not None:
                        candidates.append((score, block.doc_id, block.citation_id, cleaned))

        candidates.sort(key=lambda item: item[0], reverse=True)

        max_bullets = 4 if is_zh else 5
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

        # Second pass: add remaining highest-scoring facts up to max_bullets.
        if len(selected) < max_bullets:
            selected_keys = {_dedup_key(item[2]) for item in selected}
            for score, doc_id, citation_id, text in candidates:
                key = _dedup_key(text)
                if key in selected_keys:
                    continue
                if is_zh and len(selected) >= 3 and score < top_score * 0.35:
                    continue
                selected.append((doc_id, citation_id, text))
                selected_keys.add(key)
                if len(selected) >= max_bullets:
                    break

        if not selected:
            first_block = blocks[0]
            zh_fallback = CHUNK_ZH_SUMMARIES.get(first_block.citation_id) if is_zh else None
            fallback = ""
            if zh_fallback:
                fallback = zh_fallback[0]
            else:
                body_lines = first_block.body.splitlines()
                in_code_fence = _starts_in_code_fence(body_lines)
                for raw_line in body_lines:
                    stripped_line = raw_line.strip()
                    if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                        in_code_fence = not in_code_fence
                        continue
                    if in_code_fence and not wants_code:
                        continue
                    candidate = _clean_candidate_line(raw_line, wants_code=wants_code)
                    if candidate is not None:
                        fallback = candidate[:260]
                        break
            if not fallback:
                fallback = first_block.body.strip()[:260]
            header = (
                "根據您有權存取的 Nimbus 技術文件，重點整理如下："
                if is_zh
                else "Based on the retrieved documentation:"
            )
            ending = _normalize_sentence_ending(fallback, is_zh=contains_cjk(fallback))
            return f"{header}\n- {ending} [{first_block.citation_id}]"

        intro = (
            "根據您有權存取的 Nimbus 技術文件，重點整理如下："
            if is_zh
            else "Based on the retrieved Nimbus documentation:"
        )
        lines = [intro]
        for _doc_id, citation_id, sentence in selected:
            ending = _normalize_sentence_ending(sentence, is_zh=contains_cjk(sentence))
            lines.append(f"- {ending} [{citation_id}]")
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
