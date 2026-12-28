# RAG Foundry

**English** | [繁體中文](README.zh-TW.md)

Production-grade technical documentation **RAG + LangGraph** workbench powered by **PostgreSQL 16 (`pgvector`) hybrid retrieval**, **two-stage reranking**, **multi-turn query contextualization**, **SSE live streaming**, **grounded inline citations**, **SQL-level ACL enforcement**, and **automated evaluation**.

Everything runs **100% offline with zero API keys** using deterministic feature-hashing embeddings, a heuristic reranker, and a grounded mock chat model — and switches cleanly to **OpenAI** or **Gemini** via environment variables.

> **Live Demo (GitHub Pages):** [https://karevin07.github.io/rag-foundry/](https://karevin07.github.io/rag-foundry/) ([繁體中文 `?lang=zh-TW`](https://karevin07.github.io/rag-foundry/?lang=zh-TW)) — Runs an offline, zero-install browser **Mock engine** (hybrid RRF, heuristic reranker, ACL isolation, multi-turn rewriting, **cross-lingual Traditional Chinese querying**, simulated SSE, and the 28-case evaluation table). For live **PostgreSQL 16 (`pgvector` HNSW)** and **OpenAI / Gemini** providers, launch locally with [Docker Compose](#quickstart-docker-compose).

![RAG Foundry Playground — Hybrid Retrieval, Reranking, Grounded Citations & LangGraph Trace](docs/screenshots/playground-rag.png)

## Architecture

```mermaid
flowchart TD
    Docs["Synthetic Markdown Corpus\n(13 docs in data/sample_docs)"] --> Parser["Frontmatter Parser + SHA-256 Hash"]
    Parser --> Chunker["Structure-Aware Markdown Chunker\n(section_path + overlap)"]
    Chunker --> Ingest["Idempotent Transactional Ingest"]
    Ingest --> PG[("PostgreSQL 16 + pgvector\ndocuments | document_chunks\nHNSW + tsvector GIN + acl_tags GIN")]

    User["User / Web UI / API / SSE"] --> MW["X-Request-ID Middleware +\nStructured JSON Query Logger"]
    MW --> API["FastAPI Service (127.0.0.1:8084)\nPOST /query | POST /query/stream"]
    API --> History["Load Recent Conversation History\n(query_traces by conversation_id)"]
    History --> Analyze["LangGraph: analyze_query\n(contextualize follow-up -> standalone_query)"]
    Analyze --> Retrieve["hybrid_retrieve\npgvector cosine + ts_rank_cd + RRF\n(SQL acl_tags && category filter, 3x pool)"]
    PG --> Retrieve
    Retrieve -->|enable_rerank=true| Rerank["rerank_evidence\n(HeuristicReranker / LLMReranker + MMR diversity)"]
    Retrieve -->|enable_rerank=false| Grade
    Rerank --> Grade["grade_evidence\n(concept coverage + signal check + safety floor)"]
    Grade -->|Sufficient| Generate["generate_cited_answer\n([doc_id#chunk_idx] + post-check)"]
    Grade -->|Insufficient & retry < 1| Rewrite["rewrite_query\n(keyword expansion)"]
    Rewrite --> Retrieve
    Grade -->|Still insufficient| Abstain["abstain\n(explicit refusal)"]
    Generate --> Trace[("query_traces\nconversation_id, standalone_query, rerank_enabled,\nnode path, latencies, tokens, cost")]
    Abstain --> Trace
    Eval["CLI: rag-foundry eval --compare\n(28-case eval/golden_dataset.json)"] --> PG
    Eval --> EvalDB[("eval_runs\nHit@K, Recall@K, MRR, Fact Recall,\nCitation, Abstention, P50/P95")]
```

## Key Features

- **Idempotent Ingestion Pipeline**: Parses YAML frontmatter, tracks H1–H4 heading hierarchy (`section_path`), ignores `#` comments inside fenced code blocks, computes SHA-256 `content_hash`, skips unchanged documents, and atomically replaces chunks while incrementing `version` on updates.
- **Database-Layer Hybrid Retrieval & ACL Security**: Combines `pgvector` HNSW cosine similarity (`m=16, ef_construction=64, hnsw.ef_search=100`) with weighted PostgreSQL `tsvector` full-text search (`ts_rank_cd`) via **Reciprocal Rank Fusion (`rrf_k=60`)**. Access control (`acl_tags && user_acl_tags`) and `category` filters execute inside the SQL `WHERE` clause before any chunk reaches the reranker or LLM.
- **Pluggable Two-Stage Reranking (`rerank_evidence`)**:
  - `RERANKER_PROVIDER=heuristic` (default, `< 2 ms`, `$0`): fuses exact error-code / config-key matches, phrase bigrams, substantive term coverage, section-path alignment, RRF priors, and MMR-style per-document diversity.
  - `RERANKER_PROVIDER=llm` (optional): listwise JSON scoring via OpenAI/Gemini with automatic fallback to `HeuristicReranker` on malformed JSON or runtime errors.
  - `RERANKER_PROVIDER=none`: bypasses reranking (also toggleable per request via `enable_rerank`).
- **Multi-Turn Context Rewriting**: Passing `conversation_id` automatically loads recent turns from `query_traces` (or accepts explicit `chat_history`) and rewrites pronoun-heavy follow-ups (e.g., `"What about its retention window?"`) into a self-contained `standalone_query` used across retrieval, reranking, grading, and cited generation.
- **SSE Live Streaming & Request Telemetry**: `POST /api/v1/query/stream` streams `node_complete` (with node latencies), `answer_delta`, and `final` events while persisting traces to PostgreSQL. `X-Request-ID` middleware echoes/generates correlation IDs alongside structured single-line JSON query logs.
- **Corrective RAG + Grounded Citations**: Bounds rewrite retries to `MAX_QUERY_RETRIES=1`, explicitly abstains when accessible evidence is insufficient, strips formatted `Section:` headers during mock fact extraction, and verifies every inline `[doc_id#chunk_idx]` post-generation.
- **Zero-Build Bilingual Web UI (`GET /`) & Cross-Lingual zh-TW Queries**: Single-page static HTML/CSS/JS workbench with a clean **Light theme by default** (plus optional Dark toggle) and **`EN / 繁中` language switcher** (`?lang=zh-TW` and `localStorage`). Shares a Traditional Chinese engineering term bridge (`ZH_TERM_BRIDGES`) and Chinese follow-up detector across Python and the static demo so Chinese questions retrieve English docs with verified inline citations.
- **Automated 4-Mode Evaluation Suite**: 28-case benchmark (`eval/golden_dataset.json`) spanning single-doc lookups, pure semantic paraphrases, exact error/config identifiers, multi-doc synthesis, multi-turn follow-ups, ACL allowed/denied pairs, and unanswerable abstention cases — measuring `Hit@K`, `Recall@K`, `MRR`, **`Fact Recall`**, `Citation Validity`, `Abstention Accuracy`, and `P50/P95 Latency`.

## Web UI Screenshots

### SQL-Level ACL Isolation & Corrective RAG Abstention

When a `public`-scoped caller queries restricted break-glass KMS procedures, SQL `acl_tags && :tags` blocks the restricted document before retrieval, LangGraph executes one bounded `rewrite_query` retry, and the workflow explicitly abstains with zero leakage:

![RAG Foundry ACL Denied & Abstention Trace](docs/screenshots/acl-abstention.png)

### Four-Mode Evaluation Dashboard (`28` Cases, `Fact Recall`)

Live comparison persisted in `eval_runs` showing `hybrid_rrf_rerank` leading or tying every quality metric (`Hit@5`, `Recall@5`, `MRR`, `Fact Recall`, `Citation Validity`, `Abstention Acc`):

![RAG Foundry 4-Mode Evaluation Comparison](docs/screenshots/eval-comparison.png)

## Design Trade-offs

| Decision | Choice | Rationale & Trade-off |
|---|---|---|
| **Vector Store** | PostgreSQL 16 + `pgvector` HNSW | Keeps embeddings, `tsvector`, `acl_tags`, traces, conversations, and eval runs in one ACID database — zero dual-write ACL drift and simpler ops than a separate vector cluster. Revisit past ~5M chunks or >500 QPS. |
| **Two-Stage Retrieval** | RRF (`k=60`) → `3x` pool → Reranker | Dense vectors recover paraphrased intent while FTS catches exact codes (`NIM-ERR-4291`, `NIM-SCH-4091`, `NIM-DR-FENCE-01`). Heuristic reranking adds only ~5 ms total latency to lift MRR, Citation Validity, and Abstention Accuracy. |
| **MMR Diversity** | Gentle per-doc penalty in reranker | Prevents a single multi-chunk document from crowding out secondary documents during cross-doc synthesis queries. |
| **ACL Filtering** | SQL `acl_tags && :tags` | Enforces RBAC at the database layer before reranking or prompt assembly. Empty `acl_tags` fails closed (returns zero rows). |
| **Bounded Corrective RAG** | Max 1 rewrite retry + abstention | Improves recall on terse/phrased questions while capping worst-case LLM cost and latency. Explicit abstention beats confident hallucinations. |
| **Offline Default** | Deterministic hash embeddings + heuristic reranker + grounded mock LLM | Enables reproducible CI, live Postgres integration testing, and zero-key portfolio demos; real OpenAI/Gemini models swap in via env vars. |

## Quickstart (Docker Compose)

By default, the API binds only to `127.0.0.1:8084` and PostgreSQL stays strictly inside the Docker network (no host port exposure).

```bash
# 1. Start PostgreSQL (pgvector) and the FastAPI service
docker compose up -d --build

# 2. Apply versioned Alembic migrations (0001 + 0002)
docker compose exec api /app/.venv/bin/alembic upgrade head

# 3. Ingest the 13 synthetic Nimbus Data Platform docs
docker compose exec api /app/.venv/bin/rag-foundry ingest data/sample_docs

# 4. Run again to confirm idempotency (unchanged=13, chunks_written=0)
docker compose exec api /app/.venv/bin/rag-foundry ingest data/sample_docs

# 5. Run the 28-case 4-mode benchmark (vector_only / fts_only / hybrid_rrf / hybrid_rrf_rerank)
docker compose exec api /app/.venv/bin/rag-foundry eval --compare

# 6. Open the interactive Web UI
# http://127.0.0.1:8084
```

To tear down containers and volumes:

```bash
docker compose down -v
```

### Switching Providers (OpenAI / Gemini / Reranker)

Copy `.env.example` to `.env`, set the desired provider variables, and restart:

```env
LLM_PROVIDER=openai          # mock | openai | gemini
EMBEDDING_PROVIDER=openai    # mock | openai | gemini
RERANKER_PROVIDER=heuristic  # heuristic | llm | none
OPENAI_API_KEY=<your-key>
# Or for Gemini:
# LLM_PROVIDER=gemini
# EMBEDDING_PROVIDER=gemini
# GEMINI_API_KEY=<your-key>
```

> **Note:** Changing `EMBEDDING_PROVIDER` or `EMBEDDING_DIM` requires matching vector dimensions in the schema and re-ingesting documents.

### Optional Write-Endpoint Protection

Set `API_TOKEN` in `.env` to protect `POST /api/v1/documents/ingest` using constant-time verification (`hmac.compare_digest`). Callers pass either `Authorization: Bearer <token>` or `X-API-Token: <token>`.

## Local Development (`uv`)

```bash
uv sync --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

To run the live PostgreSQL integration test suite (covering `0002` migration, 13-doc idempotent ingestion, multi-turn `conversation_id`, SSE streaming persistence, ACL boundary, and 4-mode eval persistence), point `TEST_DATABASE_URL` at a migrated `pgvector/pgvector:pg16` database:

```bash
uv run alembic upgrade head
TEST_DATABASE_URL=postgresql+psycopg://rag_foundry:<pass>@127.0.0.1:5432/rag_foundry_test \
  uv run pytest tests/test_postgres_integration.py -v
```

## CLI Reference

```bash
rag-foundry migrate [REVISION]                       # Upgrade Alembic schema (default: head)
rag-foundry ingest [PATH] [--json]                   # Idempotently ingest Markdown files
rag-foundry query "QUESTION" [--mode hybrid_rrf]     # Run single or multi-turn RAG query
            [--conversation-id ID] [--rerank/--no-rerank]
            [--acl public] [--category ...] [--top-k 5] [--persist/--no-persist] [--json]
rag-foundry eval [--mode hybrid_rrf_rerank] [--compare]  # 4-mode benchmark -> eval_runs
            [--dataset eval/golden_dataset.json] [--top-k 5] [--output FILE] [--json]
rag-foundry export-demo [--output _site]             # Build static mock demo for GitHub Pages
            [--docs data/sample_docs] [--dataset eval/golden_dataset.json] [--top-k 5] [--json]
```

## HTTP API Reference

| Method | Path | Purpose | Auth |
|---|---|---|---|
| `GET` | `/` | Single-page interactive Web UI (multi-turn, SSE, 4-score chunks) | None |
| `GET` | `/health` | DB connectivity, schema readiness, corpus counts, active providers | None |
| `GET` | `/api/v1/documents` | List ingested documents (optional `category`, `acl_tag` filters) | None |
| `POST` | `/api/v1/documents/ingest` | Idempotently ingest JSON doc list or raw Markdown | Optional `API_TOKEN` |
| `POST` | `/api/v1/query` | Run LangGraph Corrective RAG (supports `conversation_id`, `chat_history`, `enable_rerank`) | None |
| `POST` | `/api/v1/query/stream` | SSE stream (`node_complete`, `answer_delta`, `final`) persisting trace on completion | None |
| `GET` | `/api/v1/traces` | Recent query traces with `conversation_id`, `standalone_query`, `rerank_enabled`, latencies, tokens, costs | None |
| `GET` | `/api/v1/eval/latest` | Latest 4-mode `eval_runs` comparison group including `fact_recall` | None |

All HTTP responses include `X-Request-ID` (echoing a safe incoming header or generating a UUID).

## Recorded Benchmark Results (Phase 2)

Measured live against PostgreSQL 16 + `pgvector` HNSW (ARM64 `aarch64`, Docker Compose smoke test, `eval/golden_dataset.json`, **28 cases**, `top_k=5`, **13 synthetic Nimbus docs / 65 chunks**, offline `mock` LLM, `deterministic-hash-384` embeddings, `heuristic` reranker, run group `3c6e5422-7ac6-4c03-93e7-a0023431adb6`):

| Mode | Rerank | Hit@5 | Recall@5 | MRR | Fact Recall | Citation Validity | Abstention Acc | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `vector_only` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7391 | 0.9130 | 0.9286 | 12.88 | 18.91 |
| `fts_only` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7826 | 0.9130 | 0.8929 | 11.94 | 15.79 |
| `hybrid_rrf` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7609 | 0.9130 | 0.9286 | 15.36 | 21.81 |
| `hybrid_rrf_rerank` | `True` | **1.0000** | **1.0000** | **1.0000** | **0.7826** | **0.9565** | **0.9643** | 20.69 | 33.83 |

*Key Takeaways:*
- `fts_only` suffers an ACL-denied false positive (`Abstention Acc = 0.8929`) due to incidental keyword overlap.
- `vector_only` trails on exact-fact grounding (`Fact Recall = 0.7391`).
- `hybrid_rrf_rerank` leads or ties **every single quality metric** (`Hit@5=1.0000`, `Recall@5=1.0000`, `MRR=1.0000`, `Fact Recall=0.7826`, `Citation Validity=0.9565`, `Abstention Acc=0.9643`) for ~8 ms additional P50 latency.

## Repository Layout

```text
alembic/                Versioned migrations (0001 initial + 0002 conversations/rerank/fact_recall)
data/sample_docs/       13 original synthetic Nimbus Data Platform Markdown documents
eval/                   28-case golden evaluation dataset with expected_facts & multi-turn cases
src/rag_foundry/
  api/                  FastAPI app, X-Request-ID middleware, SSE stream, auth guard, repository
  db/                   SQLAlchemy 2.0 ORM models and session health helpers
  eval/                 Pure metrics (incl. fact_recall) and 4-mode comparison runner
  graph/                LangGraph Corrective RAG (contextualize, rerank, retry, stream, citations)
  ingestion/            Frontmatter parser, structure-aware chunker, idempotent pipeline
  providers/            Switchable mock/OpenAI/Gemini embeddings, chat models, pricing
  retrieval/            pgvector + FTS + RRF hybrid retriever, Heuristic/LLM/NoOp rerankers
  web/                  Pure static HTML/CSS/JS workbench + browser demo_engine.js
  cli.py                Typer CLI entry point
  demo_export.py        Offline static demo exporter for GitHub Pages
tests/                  Unit, workflow, reranker, SSE/API, and live Postgres integration tests
```

## Corpus & License Note

- All documents in `data/sample_docs/` are **100% original synthetic technical documentation** authored for the fictional **Nimbus Data Platform**; no proprietary data, personal information, or third-party copyrighted material is included.
- Licensed under the [MIT License](LICENSE).
