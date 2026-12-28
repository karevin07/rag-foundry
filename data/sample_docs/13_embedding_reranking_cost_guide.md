---
doc_id: nim-finops-rag-serving
title: Embedding and Reranking Cost Optimization Guide
category: finops
acl_tags: [public, engineering, finops]
owner: ml-platform-finops
last_reviewed: 2026-11-28
status: accepted
---

# Embedding and Reranking Cost Optimization Guide

## Purpose

Vector storage, embedding refreshes, and cross-encoder reranking dominate unit economics for internal RAG assistants. This guide standardizes Nimbus serving budgets so teams maintain high retrieval precision without runaway inference bills.

## Dimensionality Reduction and Content-Hash Caching

- **Matryoshka 384-dim embeddings**: truncating 1536-dim vectors to **384 dimensions** shrinks PostgreSQL HNSW RAM footprint by **75%** while preserving **>97% Recall@10** on internal engineering queries.
- **SHA-256 `content_hash` embedding cache**: skipping unchanged documents during nightly CI ingestion cuts recurring embedding token spend by **82%** compared to naive full-corpus re-indexing.
- **Chunk sizing discipline**: keeping chunks around **750 characters** with **120-character overlap** bounds prompt context tokens and reduces duplicate cross-chunk bloat.

## Two-Stage Reranking Economics

Running a heavyweight LLM or cross-encoder over every vector hit scales poorly under interactive traffic. Nimbus applies a **two-stage retrieve-then-rerank** budget with a **`3x top_k`** candidate pool (typically 15 candidates for `top_k = 5`):

| Reranker Mode | Typical Added Latency | Estimated Cost / Query | Recommended Workload |
|---|---|---|---|
| `heuristic` (default) | **< 2 ms** | **$0.0000** | Interactive docs chat, CI, offline eval |
| `llm` (listwise JSON) | **~180 ms** | **$0.0004 / query** | High-stakes compliance review & batch QA |
| `none` | **0 ms** | **$0.0000** | Ultra-low-latency keyword lookups |

## Operational Guardrails

- When `RERANKER_PROVIDER=llm` encounters malformed JSON or provider timeouts, the pipeline automatically degrades to `heuristic` reranking rather than failing the user query.
- Monitor `estimated_cost_usd` and `rerank_enabled` in `query_traces` weekly; teams exceeding **$150/month** on listwise reranking should shift default traffic back to `heuristic` and reserve `llm` reranking for low-volume escalation routes.
- Combine reranking budgets with the single query-rewrite retry cap (`MAX_QUERY_RETRIES=1`) defined in `nim-finops-guardrails`.
