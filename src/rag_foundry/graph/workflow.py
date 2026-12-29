"""LangGraph Corrective RAG StateGraph with contextualization, rerank, retry, and streaming."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from rag_foundry.config import Settings
from rag_foundry.db.models import QueryTrace
from rag_foundry.graph.citations import verify_citations
from rag_foundry.graph.state import RAGState
from rag_foundry.providers.pricing import estimate_cost_usd
from rag_foundry.providers.text_features import (
    canonical_concepts,
    contains_cjk,
    extract_salient_tokens,
)
from rag_foundry.retrieval.reranker import Reranker, build_reranker
from rag_foundry.retrieval.types import RetrievalMode, RetrievedChunk, Retriever


def _usage_from_message(message: AIMessage) -> tuple[int, int, int]:
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        return inp, out, tot
    return 0, 0, 0


def _format_evidence(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        parts.append(
            f"--- CHUNK [{chunk.citation_id}] "
            f"(vec={chunk.vector_score:.4f}, fts={chunk.fts_score:.4f}, "
            f"rrf={chunk.rrf_score:.4f}, rerank={chunk.rerank_score:.4f}) ---\n"
            f"Section: {chunk.section_path}\n"
            f"{chunk.content}\n"
            f"--- END CHUNK ---"
        )
    return "\n\n".join(parts)


def _format_history(chat_history: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in chat_history:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip().replace("\n", " ")
        if content:
            lines.append(f"{role}: {content[:300]}")
    return "\n".join(lines)


def _safe_json_parse(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _has_minimum_lexical_overlap(query: str, chunks: list[RetrievedChunk]) -> bool:
    """Deterministic safety floor preventing hallucination when retrieved chunks are unrelated."""
    if not chunks:
        return False
    query_terms = set(extract_salient_tokens(query, drop_brand_noise=True))
    if not query_terms:
        return False
    query_concepts = canonical_concepts(query)
    combined = "\n".join(f"{chunk.section_path} {chunk.content}" for chunk in chunks)
    evidence_terms = set(extract_salient_tokens(combined, drop_brand_noise=False))
    evidence_concepts = canonical_concepts(combined)
    return bool((query_terms & evidence_terms) or (query_concepts & evidence_concepts))


def _record_step(
    state: RAGState,
    node_name: str,
    elapsed_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    provider: str = "mock",
    model: str = "grounded-mock-v1",
) -> dict[str, Any]:
    node_path = list(state.get("node_path", []))
    node_path.append(node_name)

    step_latencies = dict(state.get("step_latencies_ms", {}))
    label = node_name
    suffix = 2
    while label in step_latencies:
        label = f"{node_name}_{suffix}"
        suffix += 1
    step_latencies[label] = round(elapsed_ms, 3)

    prev_prompt = int(state.get("prompt_tokens", 0))
    prev_completion = int(state.get("completion_tokens", 0))
    prev_cost = float(state.get("estimated_cost_usd", 0.0))
    step_cost = estimate_cost_usd(provider, model, prompt_tokens, completion_tokens)

    return {
        "node_path": node_path,
        "step_latencies_ms": step_latencies,
        "prompt_tokens": prev_prompt + prompt_tokens,
        "completion_tokens": prev_completion + completion_tokens,
        "total_tokens": prev_prompt + prev_completion + prompt_tokens + completion_tokens,
        "estimated_cost_usd": round(prev_cost + step_cost, 8),
    }


def _chunk_answer_for_stream(answer: str) -> list[str]:
    """Split answer into readable line/sentence segments for progressive SSE streaming."""
    if not answer:
        return []
    lines = answer.splitlines(keepends=True)
    deltas: list[str] = []
    for line in lines:
        if len(line) <= 90:
            deltas.append(line)
        else:
            words = line.split(" ")
            buf: list[str] = []
            buf_len = 0
            for word in words:
                add_len = len(word) + (1 if buf else 0)
                if buf and buf_len + add_len > 70:
                    deltas.append(" ".join(buf) + " ")
                    buf = [word]
                    buf_len = len(word)
                else:
                    buf.append(word)
                    buf_len += add_len
            if buf:
                deltas.append(" ".join(buf))
    return deltas


def build_rag_graph(
    *,
    retriever: Retriever,
    chat_model: BaseChatModel,
    reranker: Reranker | None = None,
    llm_provider: str = "mock",
    llm_model: str = "grounded-mock-v1",
):
    """Compile the LangGraph Corrective RAG StateGraph."""

    def analyze_query(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        history_text = _format_history(state.get("chat_history") or [])
        human_payload = (
            f"HISTORY:\n{history_text}\n\nQUERY: {query}" if history_text else f"QUERY: {query}"
        )

        response = chat_model.invoke(
            [
                SystemMessage(
                    content=(
                        "[TASK:ANALYZE] Analyze the user's technical documentation question. "
                        "If HISTORY is present and QUERY contains pronouns or follow-up clues, "
                        "rewrite QUERY into a self-contained standalone_query. Respond with JSON "
                        "keys: intent, key_terms, multi_doc_expected, normalized_query, "
                        "standalone_query."
                    )
                ),
                HumanMessage(content=human_payload),
            ]
        )
        analysis = _safe_json_parse(str(response.content))
        standalone_query = str(analysis.get("standalone_query") or query).strip() or query
        inp, out, _ = _usage_from_message(response)
        telemetry = _record_step(
            state,
            "analyze_query",
            (time.perf_counter() - t0) * 1000.0,
            prompt_tokens=inp,
            completion_tokens=out,
            provider=llm_provider,
            model=llm_model,
        )
        return {
            "standalone_query": standalone_query,
            "active_query": standalone_query,
            "analysis": analysis,
            **telemetry,
        }

    def hybrid_retrieve(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        active_query = state.get("active_query") or state.get("standalone_query") or state["query"]
        fetch_k = (
            int(state.get("candidate_k", state.get("top_k", 5)))
            if state.get("rerank_enabled", False) and reranker is not None
            else int(state.get("top_k", 5))
        )
        chunks = retriever.retrieve(
            active_query,
            top_k=fetch_k,
            mode=state.get("mode", "hybrid_rrf"),
            category=state.get("category"),
            acl_tags=state.get("acl_tags", ["public"]),
        )
        telemetry = _record_step(
            state,
            "hybrid_retrieve",
            (time.perf_counter() - t0) * 1000.0,
        )
        return {
            "retrieved_chunks": chunks,
            **telemetry,
        }

    def rerank_evidence(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        standalone_query = state.get("standalone_query") or state["query"]
        chunks = state.get("retrieved_chunks", [])
        top_k = int(state.get("top_k", 5))

        reranked = (
            reranker.rerank(standalone_query, chunks, top_k=top_k)
            if reranker is not None
            else chunks[:top_k]
        )
        telemetry = _record_step(
            state,
            "rerank_evidence",
            (time.perf_counter() - t0) * 1000.0,
        )
        return {
            "retrieved_chunks": reranked,
            **telemetry,
        }

    def grade_evidence(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        eval_query = state.get("standalone_query") or state["query"]
        chunks = state.get("retrieved_chunks", [])

        if not chunks:
            telemetry = _record_step(
                state,
                "grade_evidence",
                (time.perf_counter() - t0) * 1000.0,
            )
            return {
                "evidence_sufficient": False,
                "grade_reason": "No accessible chunks matched the query and ACL filter.",
                **telemetry,
            }

        evidence_text = _format_evidence(chunks)
        response = chat_model.invoke(
            [
                SystemMessage(
                    content=(
                        "[TASK:GRADE] Determine whether the retrieved chunks contain sufficient "
                        "grounded evidence to answer the QUERY without guessing. Respond with "
                        "JSON keys: sufficient (bool), reason (str)."
                    )
                ),
                HumanMessage(content=f"QUERY: {eval_query}\n\n{evidence_text}"),
            ]
        )
        parsed = _safe_json_parse(str(response.content))
        sufficient = bool(parsed.get("sufficient", False))
        reason = str(parsed.get("reason") or "Evidence evaluation completed.")

        if sufficient and not _has_minimum_lexical_overlap(eval_query, chunks):
            sufficient = False
            reason = "Safety floor triggered: zero substantive term overlap with retrieved chunks."

        inp, out, _ = _usage_from_message(response)
        telemetry = _record_step(
            state,
            "grade_evidence",
            (time.perf_counter() - t0) * 1000.0,
            prompt_tokens=inp,
            completion_tokens=out,
            provider=llm_provider,
            model=llm_model,
        )
        return {
            "evidence_sufficient": sufficient,
            "grade_reason": reason,
            **telemetry,
        }

    def rewrite_query(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        base_query = state.get("standalone_query") or state["query"]
        response = chat_model.invoke(
            [
                SystemMessage(
                    content=(
                        "[TASK:REWRITE] Rewrite the user question into a concise, high-recall "
                        "technical search query with domain keywords only."
                    )
                ),
                HumanMessage(content=f"QUERY: {base_query}"),
            ]
        )
        rewritten = str(response.content).strip() or base_query
        inp, out, _ = _usage_from_message(response)
        telemetry = _record_step(
            state,
            "rewrite_query",
            (time.perf_counter() - t0) * 1000.0,
            prompt_tokens=inp,
            completion_tokens=out,
            provider=llm_provider,
            model=llm_model,
        )
        return {
            "active_query": rewritten,
            "rewritten_query": rewritten,
            "retry_count": int(state.get("retry_count", 0)) + 1,
            **telemetry,
        }

    def generate_cited_answer(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        eval_query = state.get("standalone_query") or state["query"]
        chunks = state.get("retrieved_chunks", [])
        evidence_text = _format_evidence(chunks)
        response = chat_model.invoke(
            [
                SystemMessage(
                    content=(
                        "[TASK:GENERATE] Answer the QUERY strictly using the provided chunks. "
                        "Attach inline citations formatted exactly as [doc_id#chunk_index] to "
                        "every factual claim. Do not invent facts or citations."
                    )
                ),
                HumanMessage(content=f"QUERY: {eval_query}\n\n{evidence_text}"),
            ]
        )
        answer = str(response.content).strip()
        citations, validity = verify_citations(answer, chunks, abstained=False)
        inp, out, _ = _usage_from_message(response)
        telemetry = _record_step(
            state,
            "generate_cited_answer",
            (time.perf_counter() - t0) * 1000.0,
            prompt_tokens=inp,
            completion_tokens=out,
            provider=llm_provider,
            model=llm_model,
        )
        return {
            "answer": answer,
            "abstained": False,
            "abstention_reason": None,
            "citations": citations,
            "citation_validity": validity,
            **telemetry,
        }

    def abstain(state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        reason = state.get("grade_reason") or "Insufficient grounded evidence in accessible corpus."
        if contains_cjk(state.get("query", "")) or contains_cjk(state.get("standalone_query", "")):
            answer = (
                "無法從您目前權限可存取的技術文件中找到足夠依據來回答此問題"
                f"（為避免幻覺已明確拒答）。原因：{reason}"
            )
        else:
            answer = (
                "I cannot answer this question from the documentation you are authorized to "
                f"access. Reason: {reason}"
            )
        telemetry = _record_step(
            state,
            "abstain",
            (time.perf_counter() - t0) * 1000.0,
        )
        return {
            "answer": answer,
            "abstained": True,
            "abstention_reason": reason,
            "citations": [],
            "citation_validity": 1.0,
            **telemetry,
        }

    def route_after_retrieve(state: RAGState) -> str:
        if state.get("rerank_enabled", False) and reranker is not None:
            return "rerank_evidence"
        return "grade_evidence"

    def route_after_grade(state: RAGState) -> str:
        if state.get("evidence_sufficient", False):
            return "generate_cited_answer"
        if int(state.get("retry_count", 0)) < int(state.get("max_retries", 1)):
            return "rewrite_query"
        return "abstain"

    builder = StateGraph(RAGState)
    builder.add_node("analyze_query", analyze_query)
    builder.add_node("hybrid_retrieve", hybrid_retrieve)
    builder.add_node("rerank_evidence", rerank_evidence)
    builder.add_node("grade_evidence", grade_evidence)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate_cited_answer", generate_cited_answer)
    builder.add_node("abstain", abstain)

    builder.add_edge(START, "analyze_query")
    builder.add_edge("analyze_query", "hybrid_retrieve")
    builder.add_conditional_edges(
        "hybrid_retrieve",
        route_after_retrieve,
        {
            "rerank_evidence": "rerank_evidence",
            "grade_evidence": "grade_evidence",
        },
    )
    builder.add_edge("rerank_evidence", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {
            "generate_cited_answer": "generate_cited_answer",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    builder.add_edge("rewrite_query", "hybrid_retrieve")
    builder.add_edge("generate_cited_answer", END)
    builder.add_edge("abstain", END)

    return builder.compile()


class RAGPipeline:
    """High-level facade executing and streaming the compiled LangGraph workflow."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: Retriever,
        chat_model: BaseChatModel,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.chat_model = chat_model
        self.reranker = (
            reranker if reranker is not None else build_reranker(settings, chat_model=chat_model)
        )
        self._graph = build_rag_graph(
            retriever=retriever,
            chat_model=chat_model,
            reranker=self.reranker,
            llm_provider=settings.llm_provider,
            llm_model=settings.active_llm_model,
        )

    def _build_initial_state(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        category: str | None,
        acl_tags: list[str] | None,
        top_k: int | None,
        conversation_id: str | None,
        chat_history: list[dict[str, str]] | None,
        enable_rerank: bool,
    ) -> tuple[RAGState, list[str]]:
        effective_acl = sorted(
            {
                tag.strip().lower()
                for tag in (acl_tags if acl_tags is not None else ["public"])
                if tag.strip()
            }
        )
        resolved_top_k = top_k if top_k is not None else self.settings.retrieval_top_k
        rerank_active = bool(enable_rerank and self.settings.reranker_provider != "none")
        multiplier = self.settings.rerank_candidate_multiplier
        candidate_k = (
            min(20, max(resolved_top_k * multiplier, 12)) if rerank_active else resolved_top_k
        )

        initial_state: RAGState = {
            "trace_id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "chat_history": list(chat_history or []),
            "query": query.strip(),
            "standalone_query": query.strip(),
            "active_query": query.strip(),
            "rewritten_query": None,
            "mode": mode,
            "category": category.strip().lower() if category else None,
            "acl_tags": effective_acl,
            "top_k": resolved_top_k,
            "candidate_k": candidate_k,
            "rerank_enabled": rerank_active,
            "max_retries": self.settings.max_query_retries,
            "retry_count": 0,
            "node_path": [],
            "step_latencies_ms": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
        return initial_state, effective_acl

    def _finalize_result(
        self,
        result: RAGState,
        *,
        mode: RetrievalMode,
        effective_acl: list[str],
        total_latency_ms: float,
    ) -> dict[str, Any]:
        chunks = result.get("retrieved_chunks", [])
        return {
            "trace_id": result["trace_id"],
            "conversation_id": result.get("conversation_id"),
            "query": result["query"],
            "standalone_query": result.get("standalone_query") or result["query"],
            "rewritten_query": result.get("rewritten_query"),
            "retrieval_mode": mode,
            "rerank_enabled": bool(result.get("rerank_enabled", False)),
            "category_filter": result.get("category"),
            "acl_tags": effective_acl,
            "answer": result.get("answer", ""),
            "abstained": bool(result.get("abstained", False)),
            "abstention_reason": result.get("abstention_reason"),
            "citations": result.get("citations", []),
            "citation_validity": float(result.get("citation_validity", 0.0)),
            "retrieved_chunks": [chunk.to_dict() for chunk in chunks],
            "node_path": list(result.get("node_path", [])),
            "step_latencies_ms": dict(result.get("step_latencies_ms", {})),
            "total_latency_ms": round(total_latency_ms, 3),
            "retry_count": int(result.get("retry_count", 0)),
            "prompt_tokens": int(result.get("prompt_tokens", 0)),
            "completion_tokens": int(result.get("completion_tokens", 0)),
            "total_tokens": int(result.get("total_tokens", 0)),
            "estimated_cost_usd": float(result.get("estimated_cost_usd", 0.0)),
            "llm_provider": self.settings.llm_provider,
            "embedding_provider": self.settings.embedding_provider,
        }

    def run(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf",
        category: str | None = None,
        acl_tags: list[str] | None = None,
        top_k: int | None = None,
        conversation_id: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
        enable_rerank: bool = True,
    ) -> dict[str, Any]:
        """Execute one end-to-end Corrective RAG query and return structured trace output."""
        initial_state, effective_acl = self._build_initial_state(
            query,
            mode=mode,
            category=category,
            acl_tags=acl_tags,
            top_k=top_k,
            conversation_id=conversation_id,
            chat_history=chat_history,
            enable_rerank=enable_rerank,
        )
        start = time.perf_counter()
        result: RAGState = self._graph.invoke(initial_state)
        total_latency_ms = (time.perf_counter() - start) * 1000.0
        return self._finalize_result(
            result,
            mode=mode,
            effective_acl=effective_acl,
            total_latency_ms=total_latency_ms,
        )

    def stream(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf",
        category: str | None = None,
        acl_tags: list[str] | None = None,
        top_k: int | None = None,
        conversation_id: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
        enable_rerank: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream LangGraph node completion events, answer deltas, and final result."""
        initial_state, effective_acl = self._build_initial_state(
            query,
            mode=mode,
            category=category,
            acl_tags=acl_tags,
            top_k=top_k,
            conversation_id=conversation_id,
            chat_history=chat_history,
            enable_rerank=enable_rerank,
        )
        merged_state: RAGState = dict(initial_state)
        start = time.perf_counter()

        for update in self._graph.stream(initial_state, stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            for node_name, delta in update.items():
                if not isinstance(delta, dict):
                    continue
                merged_state.update(delta)
                step_latencies = merged_state.get("step_latencies_ms", {})
                node_path = merged_state.get("node_path", [])
                # Grab the most recently written latency key matching this node.
                matching_keys = [
                    k for k in step_latencies if k == node_name or k.startswith(f"{node_name}_")
                ]
                latency_ms = step_latencies[matching_keys[-1]] if matching_keys else 0.0
                yield {
                    "event": "node_complete",
                    "data": {
                        "node": node_name,
                        "latency_ms": latency_ms,
                        "node_path": list(node_path),
                        "retry_count": int(merged_state.get("retry_count", 0)),
                        "standalone_query": merged_state.get("standalone_query"),
                        "rewritten_query": merged_state.get("rewritten_query"),
                        "retrieved_count": len(merged_state.get("retrieved_chunks", [])),
                    },
                }

        total_latency_ms = (time.perf_counter() - start) * 1000.0
        final_result = self._finalize_result(
            merged_state,
            mode=mode,
            effective_acl=effective_acl,
            total_latency_ms=total_latency_ms,
        )
        for chunk_text in _chunk_answer_for_stream(final_result["answer"]):
            yield {"event": "answer_delta", "data": {"delta": chunk_text}}
        yield {"event": "final", "data": final_result}


def persist_query_trace(session: Session, result: dict[str, Any]) -> QueryTrace:
    """Persist a completed workflow result into query_traces."""
    trace = QueryTrace(
        id=result["trace_id"],
        conversation_id=result.get("conversation_id"),
        query_text=result["query"],
        standalone_query=result.get("standalone_query"),
        rewritten_query=result.get("rewritten_query"),
        retrieval_mode=result["retrieval_mode"],
        rerank_enabled=bool(result.get("rerank_enabled", False)),
        category_filter=result.get("category_filter"),
        acl_tags=result.get("acl_tags", ["public"]),
        answer=result["answer"],
        abstained=bool(result["abstained"]),
        abstention_reason=result.get("abstention_reason"),
        citations=result.get("citations", []),
        citation_validity=float(result["citation_validity"]),
        retrieved_chunks=result.get("retrieved_chunks", []),
        node_path=result.get("node_path", []),
        step_latencies_ms=result.get("step_latencies_ms", {}),
        total_latency_ms=float(result["total_latency_ms"]),
        retry_count=int(result["retry_count"]),
        prompt_tokens=int(result["prompt_tokens"]),
        completion_tokens=int(result["completion_tokens"]),
        total_tokens=int(result["total_tokens"]),
        estimated_cost_usd=float(result["estimated_cost_usd"]),
        llm_provider=result["llm_provider"],
        embedding_provider=result["embedding_provider"],
    )
    session.add(trace)
    session.flush()
    return trace
