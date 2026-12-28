"""PostgreSQL pgvector + FTS hybrid retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.embeddings import Embeddings
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.parser import ParsedDocument
from rag_foundry.providers.text_features import build_pg_or_tsquery, extract_salient_tokens
from rag_foundry.retrieval.types import RetrievalMode, RetrievedChunk


def _format_pgvector(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    vector_hits: list[RetrievedChunk],
    fts_hits: list[RetrievedChunk],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse vector and full-text ranked lists using Reciprocal Rank Fusion."""
    merged: dict[tuple[str, int], RetrievedChunk] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        key = (hit.doc_id, hit.chunk_index)
        entry = merged.get(key)
        if entry is None:
            entry = replace(hit, vector_rank=rank, rrf_score=0.0)
            merged[key] = entry
        else:
            entry.vector_score = hit.vector_score
            entry.vector_rank = rank
        entry.rrf_score += 1.0 / (rrf_k + rank)

    for rank, hit in enumerate(fts_hits, start=1):
        key = (hit.doc_id, hit.chunk_index)
        entry = merged.get(key)
        if entry is None:
            entry = replace(hit, fts_rank=rank, rrf_score=0.0)
            merged[key] = entry
        else:
            entry.fts_score = hit.fts_score
            entry.fts_rank = rank
        entry.rrf_score += 1.0 / (rrf_k + rank)

    ranked = sorted(
        merged.values(),
        key=lambda item: (item.rrf_score, item.vector_score, item.fts_score),
        reverse=True,
    )
    return ranked[:top_k]


def _row_to_chunk(row: Any, *, vector_score: float = 0.0, fts_score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        doc_id=str(row.doc_id),
        title=str(row.title),
        chunk_index=int(row.chunk_index),
        section_path=str(row.section_path),
        content=str(row.content),
        category=str(row.category),
        acl_tags=list(row.acl_tags or []),
        vector_score=vector_score,
        fts_score=fts_score,
    )


class PgVectorHybridRetriever:
    """Hybrid retriever executing pgvector HNSW cosine and PostgreSQL FTS queries."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embeddings: Embeddings,
        *,
        rrf_k: int = 60,
        ef_search: int = 100,
    ) -> None:
        self._session_factory = session_factory
        self._embeddings = embeddings
        self._rrf_k = rrf_k
        self._ef_search = ef_search

    def _vector_search(
        self,
        session: Session,
        query: str,
        *,
        candidate_k: int,
        category: str | None,
        acl_tags: list[str],
    ) -> list[RetrievedChunk]:
        query_vec = self._embeddings.embed_query(query)
        vec_literal = _format_pgvector(query_vec)

        session.execute(text(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}"))
        sql = """
            SELECT
                c.doc_id,
                d.title,
                c.chunk_index,
                c.section_path,
                c.content,
                c.category,
                c.acl_tags,
                1 - (c.embedding <=> CAST(:embedding AS vector)) AS vector_score
            FROM document_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.acl_tags && CAST(:acl_tags AS text[])
        """
        params: dict[str, Any] = {
            "embedding": vec_literal,
            "acl_tags": acl_tags,
            "candidate_k": candidate_k,
        }
        if category:
            sql += " AND c.category = :category"
            params["category"] = category
        sql += " ORDER BY c.embedding <=> CAST(:embedding AS vector) ASC LIMIT :candidate_k"

        rows = session.execute(text(sql), params).fetchall()
        return [
            _row_to_chunk(row, vector_score=max(0.0, float(row.vector_score or 0.0)))
            for row in rows
        ]

    def _fts_search(
        self,
        session: Session,
        query: str,
        *,
        candidate_k: int,
        category: str | None,
        acl_tags: list[str],
    ) -> list[RetrievedChunk]:
        or_query = build_pg_or_tsquery(query)
        if not or_query:
            return []

        sql = """
            SELECT
                c.doc_id,
                d.title,
                c.chunk_index,
                c.section_path,
                c.content,
                c.category,
                c.acl_tags,
                (
                    0.7 * ts_rank_cd(c.tsv, to_tsquery('english', :or_query), 32) +
                    0.3 * ts_rank_cd(c.tsv, plainto_tsquery('english', :raw_query), 32)
                ) AS fts_score
            FROM document_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.tsv @@ to_tsquery('english', :or_query)
              AND c.acl_tags && CAST(:acl_tags AS text[])
        """
        params: dict[str, Any] = {
            "or_query": or_query,
            "raw_query": query,
            "acl_tags": acl_tags,
            "candidate_k": candidate_k,
        }
        if category:
            sql += " AND c.category = :category"
            params["category"] = category
        sql += " ORDER BY fts_score DESC, c.doc_id ASC, c.chunk_index ASC LIMIT :candidate_k"

        rows = session.execute(text(sql), params).fetchall()
        return [_row_to_chunk(row, fts_score=float(row.fts_score or 0.0)) for row in rows]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rrf",
        category: str | None = None,
        acl_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        effective_acl = sorted({tag.strip().lower() for tag in (acl_tags or []) if tag.strip()})
        if not effective_acl:
            return []

        normalized_category = category.strip().lower() if category else None
        candidate_k = max(top_k * 4, 20)

        with self._session_factory() as session:
            if mode == "vector_only":
                hits = self._vector_search(
                    session,
                    query,
                    candidate_k=top_k,
                    category=normalized_category,
                    acl_tags=effective_acl,
                )
                return [
                    replace(hit, vector_rank=rank, rrf_score=hit.vector_score)
                    for rank, hit in enumerate(hits, start=1)
                ]

            if mode == "fts_only":
                hits = self._fts_search(
                    session,
                    query,
                    candidate_k=top_k,
                    category=normalized_category,
                    acl_tags=effective_acl,
                )
                return [
                    replace(hit, fts_rank=rank, rrf_score=hit.fts_score)
                    for rank, hit in enumerate(hits, start=1)
                ]

            vector_hits = self._vector_search(
                session,
                query,
                candidate_k=candidate_k,
                category=normalized_category,
                acl_tags=effective_acl,
            )
            fts_hits = self._fts_search(
                session,
                query,
                candidate_k=candidate_k,
                category=normalized_category,
                acl_tags=effective_acl,
            )
            return reciprocal_rank_fusion(vector_hits, fts_hits, top_k=top_k, rrf_k=self._rrf_k)


@dataclass
class _StoredMemoryChunk:
    doc_id: str
    title: str
    chunk_index: int
    section_path: str
    content: str
    category: str
    acl_tags: list[str]
    embedding: list[float]
    term_counts: Counter[str]
    section_terms: set[str]


class InMemoryHybridRetriever:
    """In-memory mirror of PgVectorHybridRetriever for fast offline unit and API tests."""

    def __init__(self, embeddings: Embeddings, *, rrf_k: int = 60) -> None:
        self._embeddings = embeddings
        self._rrf_k = rrf_k
        self._chunks: list[_StoredMemoryChunk] = []

    def upsert_documents(
        self,
        documents: list[ParsedDocument],
        *,
        chunk_size: int = 750,
        chunk_overlap: int = 120,
    ) -> int:
        """Replace chunks for the supplied documents and return chunks written."""
        written = 0
        for doc in documents:
            self._chunks = [c for c in self._chunks if c.doc_id != doc.doc_id]
            drafts = chunk_markdown(
                title=doc.title,
                body=doc.body,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            vectors = self._embeddings.embed_documents([d.embedding_text for d in drafts])
            for draft, vec in zip(drafts, vectors, strict=True):
                body_terms = extract_salient_tokens(draft.content)
                sec_terms = set(extract_salient_tokens(draft.section_path))
                self._chunks.append(
                    _StoredMemoryChunk(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        chunk_index=draft.chunk_index,
                        section_path=draft.section_path,
                        content=draft.content,
                        category=doc.category,
                        acl_tags=doc.acl_tags,
                        embedding=vec,
                        term_counts=Counter(body_terms),
                        section_terms=sec_terms,
                    )
                )
                written += 1
        return written

    def _filtered_chunks(
        self, category: str | None, acl_tags: list[str]
    ) -> list[_StoredMemoryChunk]:
        acl_set = set(acl_tags)
        return [
            chunk
            for chunk in self._chunks
            if (acl_set & set(chunk.acl_tags)) and (category is None or chunk.category == category)
        ]

    def _to_retrieved(
        self, chunk: _StoredMemoryChunk, *, vector_score: float = 0.0, fts_score: float = 0.0
    ) -> RetrievedChunk:
        return RetrievedChunk(
            doc_id=chunk.doc_id,
            title=chunk.title,
            chunk_index=chunk.chunk_index,
            section_path=chunk.section_path,
            content=chunk.content,
            category=chunk.category,
            acl_tags=list(chunk.acl_tags),
            vector_score=vector_score,
            fts_score=fts_score,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rrf",
        category: str | None = None,
        acl_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        effective_acl = sorted({tag.strip().lower() for tag in (acl_tags or []) if tag.strip()})
        if not effective_acl:
            return []

        normalized_category = category.strip().lower() if category else None
        pool = self._filtered_chunks(normalized_category, effective_acl)
        if not pool:
            return []

        query_vec = self._embeddings.embed_query(query)
        query_terms = extract_salient_tokens(query)
        query_term_set = set(query_terms)

        vector_scored = sorted(
            ((max(0.0, _cosine_similarity(query_vec, chunk.embedding)), chunk) for chunk in pool),
            key=lambda item: item[0],
            reverse=True,
        )

        fts_scored: list[tuple[float, _StoredMemoryChunk]] = []
        if query_term_set:
            total_docs = len(pool)
            doc_freq = {
                term: sum(
                    1 for chunk in pool if term in chunk.term_counts or term in chunk.section_terms
                )
                for term in query_term_set
            }
            for chunk in pool:
                score = 0.0
                for term in query_term_set:
                    tf = chunk.term_counts.get(term, 0)
                    sec_boost = 1.5 if term in chunk.section_terms else 0.0
                    if tf > 0 or sec_boost > 0.0:
                        idf = math.log((total_docs + 1.0) / (doc_freq[term] + 0.5)) + 1.0
                        norm_tf = (tf / (tf + 1.5)) + sec_boost * 0.4
                        score += norm_tf * idf
                if score > 0.0:
                    fts_scored.append((score / max(1, len(query_term_set)) * 0.35, chunk))
            fts_scored.sort(key=lambda item: item[0], reverse=True)

        candidate_k = max(top_k * 4, 20)
        vector_hits = [
            self._to_retrieved(chunk, vector_score=score)
            for score, chunk in vector_scored[:candidate_k]
        ]
        fts_hits = [
            self._to_retrieved(chunk, fts_score=score) for score, chunk in fts_scored[:candidate_k]
        ]

        if mode == "vector_only":
            return [
                replace(hit, vector_rank=rank, rrf_score=hit.vector_score)
                for rank, hit in enumerate(vector_hits[:top_k], start=1)
            ]
        if mode == "fts_only":
            return [
                replace(hit, fts_rank=rank, rrf_score=hit.fts_score)
                for rank, hit in enumerate(fts_hits[:top_k], start=1)
            ]
        return reciprocal_rank_fusion(vector_hits, fts_hits, top_k=top_k, rrf_k=self._rrf_k)
