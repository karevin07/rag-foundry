# RAG Foundry — Engineering Guidelines

## Stack & Conventions

- **Core Stack**: Python >=3.10 (`uv`), LangChain (`langchain-core`, `langchain-openai`, `langchain-google-genai`), LangGraph, PostgreSQL 16 + `pgvector`, FastAPI + zero-build static Web UI, Alembic migrations, `pytest`, and `ruff`.
- **Verification**: Before committing changes, run:
  - `uv run ruff check .`
  - `uv run ruff format --check .`
  - `uv run pytest -v`
  - When modifying database migrations, retrieval SQL, or API persistence, also verify `tests/test_postgres_integration.py` against a migrated `pgvector/pgvector:pg16` database via `TEST_DATABASE_URL`.
- **Synthetic Corpus Only**: Keep `data/sample_docs/` 100% original and synthetic. Never commit secrets, API keys, personal information, absolute local machine paths, or third-party copyrighted documentation.
- **Default Security Boundaries**:
  - Bind local HTTP services to `127.0.0.1` (default port `8084`).
  - Keep PostgreSQL on the internal Docker network without publishing port `5432` to the host by default.
  - Enforce document ACL filtering (`acl_tags && :tags`) inside SQL `WHERE` clauses before reranking or LLM generation.
  - Document optional `API_TOKEN` write protection in `.env.example` using constant-time verification (`hmac.compare_digest`).
- **ARM64 (`aarch64`) Compatibility**: All container base images and pinned wheels must support both `linux/amd64` and `linux/arm64` (e.g., `pgvector/pgvector:pg16`, `python:3.12-slim`).
