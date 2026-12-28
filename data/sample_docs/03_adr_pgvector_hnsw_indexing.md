---
doc_id: nim-adr-pgvector
title: ADR-007 Vector Indexing Selection with pgvector HNSW
category: adr
acl_tags: [public, engineering]
owner: search-architecture
last_reviewed: 2026-11-02
status: accepted
---

# ADR-007: Vector Indexing Selection with pgvector HNSW

## Context

Nimbus hosts an internal technical knowledge assistant over **100k–500k** documentation chunks. We needed a vector index that supports transactional consistency with document ACL tags, fast updates during continuous ingestion, zero separate vector database operations, and **Recall@10 >= 0.95** at sub-50 ms p95 query latency.

## Options Considered

### Option A: Standalone Vector Database (Qdrant / Milvus)

- Delivers high raw throughput above 10M vectors.
- Requires dual-write synchronization with PostgreSQL metadata and ACL permissions, introducing eventual-consistency windows where deleted or restricted documents could briefly remain searchable.
- Increases operational surface area with another stateful cluster to monitor and back up.

### Option B: PostgreSQL `pgvector` with IVFFlat

- Keeps embeddings and ACL metadata in one ACID database.
- Requires training cluster centroids (`lists = 100..500`) after loading representative data; recall drops sharply when corpus distribution shifts or new categories are added incrementally.
- Needs periodic index rebuilds under heavy update workloads.

### Option C: PostgreSQL `pgvector` with HNSW + Hybrid FTS (Chosen)

- Single PostgreSQL 16 instance stores embeddings, `tsvector` full-text indexes, `acl_tags`, and audit traces with strong transactional guarantees.
- HNSW handles incremental inserts and atomic chunk replacements without retraining centroids.
- Combining cosine similarity with PostgreSQL `ts_rank_cd` via **Reciprocal Rank Fusion (`rrf_k = 60`)** recovers exact error codes, identifiers, and configuration keys that pure dense embeddings frequently miss.

## Decision

We standardize on **PostgreSQL 16 + `pgvector` HNSW** using `vector_cosine_ops` with the following build and query parameters:

```sql
-- Standardized HNSW index parameters for Nimbus document chunks
CREATE INDEX ix_document_chunks_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Query-time recall tuning inside read transactions
SET LOCAL hnsw.ef_search = 100;
```

- `m = 16` balances graph connectivity and RAM footprint (~1.5x vector storage overhead).
- `ef_construction = 64` achieves high recall while keeping index build times fast on ARM64 nodes.
- `hnsw.ef_search = 100` provides >95% Recall@10 over filtered subsets.

## Consequences and Revisit Triggers

- Re-evaluate Option A only if corpus size exceeds **5 million chunks** or sustained QPS crosses **500 vector queries/sec**.
- Always enforce `acl_tags && :user_tags` inside the same SQL `WHERE` clause so unauthorized chunks are never returned to the reranker or LLM prompt.
