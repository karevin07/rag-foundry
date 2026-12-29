# Changelog

All notable changes to **RAG Foundry** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-29

### Added

- **Hybrid Retrieval & Idempotent Ingestion**
  - PostgreSQL 16 + `pgvector` HNSW (`m=16, ef_construction=64, hnsw.ef_search=100`) combined with weighted PostgreSQL `tsvector` full-text search (`ts_rank_cd`) via Reciprocal Rank Fusion (`rrf_k=60`).
  - Structure-aware Markdown frontmatter parser and heading-hierarchy chunker (`section_path` + overlap, ignoring `#` comments inside fenced code blocks) with SHA-256 `content_hash` deduplication and transactional replacement.
  - Versioned Alembic migrations (`0001` initial schema and `0002` conversation sessions, reranking metadata, and `fact_recall` evaluation fields).
- **Security & Access Control**
  - Database-layer SQL ACL enforcement (`acl_tags && :tags`) executed before reranking or generation, failing closed when `acl_tags` is empty.
  - Optional `API_TOKEN` write-endpoint protection for `POST /api/v1/documents/ingest` using constant-time verification (`hmac.compare_digest`).
  - Local-first Docker Compose defaults binding HTTP only to `127.0.0.1:8084` with PostgreSQL isolated on the internal container network.
- **Two-Stage Reranking & LangGraph Corrective RAG**
  - Pluggable `rerank_evidence` stage with offline `HeuristicReranker` + MMR per-document diversity (default) and optional `LLMReranker` with automatic heuristic fallback.
  - Multi-turn `conversation_id` contextualization rewriting follow-up questions into self-contained `standalone_query` values from persisted `query_traces` or explicit `chat_history`.
  - Bounded Corrective RAG `StateGraph` (`MAX_QUERY_RETRIES=1`) with explicit abstention on insufficient evidence and post-generation `[doc_id#chunk_idx]` citation verification.
  - Server-Sent Events streaming (`POST /api/v1/query/stream`), `X-Request-ID` correlation middleware, structured JSON query logs, and token/cost telemetry persisted to `query_traces`.
- **Switchable Providers & Cross-Platform Packaging**
  - Zero-key offline defaults (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=mock`, `RERANKER_PROVIDER=heuristic`) plus environment-driven OpenAI and Gemini integrations via `langchain-core`.
  - Multi-arch ARM64 (`aarch64`) / AMD64 Docker images (`python:3.12-slim`, `pgvector/pgvector:pg16`), GitHub Actions CI (`lint-and-unit` + `postgres-integration`), and MIT License.
- **Synthetic Corpus & Automated Evaluation**
  - 13 original synthetic Nimbus Data Platform Markdown documents (65 chunks) covering lakehouse compaction, streaming SLAs, pgvector HNSW ADR, RBAC/PII governance, FinOps guardrails/contracts, rate limiting, postmortem, break-glass KMS, schema evolution, data quality SLOs, DR failover, and RAG serving economics.
  - 28-case golden benchmark (`eval/golden_dataset.json`) comparing `vector_only`, `fts_only`, `hybrid_rrf`, and `hybrid_rrf_rerank` on `Hit@K`, `Recall@K`, `MRR`, `Fact Recall`, `Citation Validity`, `Abstention Accuracy`, and `P50/P95 Latency`.
- **Bilingual Zero-Build Web UI & Static GitHub Pages Demo**
  - Single-page Light-first (optional Dark toggle) workbench with `EN / 繁中` switcher (`?lang=zh-TW` / `localStorage`), multi-turn session history, streaming node progress, 4-score evidence chunk cards (`vec / fts / rrf / rerank`), Corpus Explorer, Query Traces, and Evaluation dashboard.
  - XSS-safe pure-DOM Markdown answer renderer (`<strong>`, `<code>`, lists, and clickable inline citation pills that expand and highlight source chunks) with raw-marker stripping in chat history previews.
  - Clean prose extraction skipping fenced code blocks, mid-fence overlap fragments, SQL/CLI lines, and incomplete colon lead-ins, with normalized trailing punctuation and intact short bullet clauses.
  - Cross-lingual Traditional Chinese (`zh-TW`) querying and follow-up detection via shared `ZH_TERM_BRIDGES` plus 65 ACL-safe chunk-level Traditional Chinese factual summaries, paired with `README.zh-TW.md`.
  - `rag-foundry export-demo` CLI and `.github/workflows/pages.yml` deploying a self-contained offline browser demo to GitHub Pages.
