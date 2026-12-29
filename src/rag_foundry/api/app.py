"""FastAPI application factory exposing RAG APIs, SSE streaming, and static Web UI."""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rag_foundry import __version__
from rag_foundry.api.auth import verify_write_token
from rag_foundry.api.repository import AppRepository, PostgresRepository
from rag_foundry.api.schemas import (
    DocumentListResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    LatestEvalResponse,
    QueryRequest,
    QueryResponse,
    TraceListResponse,
)
from rag_foundry.config import Settings, get_settings
from rag_foundry.db.session import create_session_factory
from rag_foundry.graph.workflow import RAGPipeline
from rag_foundry.ingestion.parser import ParsedDocument, parse_markdown_document
from rag_foundry.providers.embeddings import build_embeddings
from rag_foundry.providers.llm import build_chat_model
from rag_foundry.retrieval.hybrid import PgVectorHybridRetriever
from rag_foundry.retrieval.reranker import build_reranker

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_REQUEST_ID_SAFE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
query_logger = logging.getLogger("rag_foundry.query")


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _log_query_event(request_id: str, result: dict[str, Any], *, streamed: bool) -> None:
    payload = {
        "event": "rag_query_completed",
        "request_id": request_id,
        "trace_id": result.get("trace_id"),
        "conversation_id": result.get("conversation_id"),
        "mode": result.get("retrieval_mode"),
        "rerank_enabled": result.get("rerank_enabled"),
        "streamed": streamed,
        "abstained": result.get("abstained"),
        "citation_validity": result.get("citation_validity"),
        "retry_count": result.get("retry_count"),
        "total_latency_ms": result.get("total_latency_ms"),
        "total_tokens": result.get("total_tokens"),
        "estimated_cost_usd": result.get("estimated_cost_usd"),
    }
    query_logger.info(json.dumps(payload, separators=(",", ":")))


def _resolve_chat_history(
    payload: QueryRequest,
    repo: AppRepository,
    settings: Settings,
) -> list[dict[str, str]]:
    if payload.chat_history is not None:
        return [{"role": m.role, "content": m.content} for m in payload.chat_history]
    if payload.conversation_id:
        return repo.get_conversation_history(
            payload.conversation_id,
            limit=settings.conversation_history_turns,
        )
    return []


def create_app(
    *,
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    repository: AppRepository | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    if pipeline is None or repository is None:
        _engine, session_factory = create_session_factory(resolved_settings.database_url)
        embeddings = build_embeddings(resolved_settings)
        if pipeline is None:
            chat_model = build_chat_model(resolved_settings)
            reranker = build_reranker(resolved_settings, chat_model=chat_model)
            retriever = PgVectorHybridRetriever(
                session_factory=session_factory,
                embeddings=embeddings,
                rrf_k=resolved_settings.rrf_k,
            )
            pipeline = RAGPipeline(
                settings=resolved_settings,
                retriever=retriever,
                chat_model=chat_model,
                reranker=reranker,
            )
        if repository is None:
            repository = PostgresRepository(
                settings=resolved_settings,
                session_factory=session_factory,
                embeddings=embeddings,
            )

    app = FastAPI(
        title="RAG Foundry API",
        version=__version__,
        description=(
            "Production-grade technical documentation RAG + LangGraph platform "
            "powered by PostgreSQL pgvector hybrid retrieval, reranking, multi-turn "
            "contextualization, and SSE streaming."
        ),
    )
    app.state.settings = resolved_settings
    app.state.pipeline = pipeline
    app.state.repository = repository

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        incoming = (request.headers.get("X-Request-ID") or "").strip()
        req_id = incoming if _REQUEST_ID_SAFE_RE.match(incoming) else str(uuid.uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return FileResponse(index_path)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        repo: AppRepository = request.app.state.repository
        db_info = repo.health()
        overall = "ok" if db_info.get("database_connected") else "degraded"
        return HealthResponse(
            status=overall,
            app_name=cfg.app_name,
            database_connected=bool(db_info.get("database_connected")),
            schema_ready=bool(db_info.get("schema_ready")),
            document_count=int(db_info.get("document_count", 0)),
            chunk_count=int(db_info.get("chunk_count", 0)),
            llm_provider=cfg.llm_provider,
            llm_model=cfg.active_llm_model,
            embedding_provider=cfg.embedding_provider,
            embedding_model=cfg.active_embedding_model,
            api_token_enabled=bool(cfg.api_token),
            error=db_info.get("error"),
        )

    @app.get("/api/v1/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        request: Request,
        category: str | None = Query(default=None),
        acl_tag: str | None = Query(default=None),
    ) -> DocumentListResponse:
        repo: AppRepository = request.app.state.repository
        docs = repo.list_documents(category=category, acl_tag=acl_tag)
        return DocumentListResponse(count=len(docs), documents=docs)

    @app.post(
        "/api/v1/documents/ingest",
        response_model=IngestResponse,
        tags=["documents"],
        dependencies=[Depends(verify_write_token)],
    )
    def ingest_endpoint(payload: IngestRequest, request: Request) -> IngestResponse:
        repo: AppRepository = request.app.state.repository
        parsed_docs: list[ParsedDocument] = []

        if payload.documents:
            for idx, item in enumerate(payload.documents):
                source = item.source_path or f"{item.doc_id or f'api-doc-{idx + 1}'}.md"
                parsed_docs.append(
                    parse_markdown_document(
                        item.content,
                        source_path=source,
                        override_doc_id=item.doc_id,
                        override_title=item.title,
                        override_category=item.category,
                        override_acl_tags=item.acl_tags,
                        override_metadata=item.metadata,
                    )
                )
        elif payload.raw_markdown:
            source = payload.source_path or "uploaded.md"
            parsed_docs.append(
                parse_markdown_document(
                    payload.raw_markdown,
                    source_path=source,
                    override_category=payload.category,
                    override_acl_tags=payload.acl_tags,
                )
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either 'documents' or 'raw_markdown' in request body.",
            )

        summary = repo.ingest(parsed_docs)
        return IngestResponse(**summary)

    @app.post("/api/v1/query", response_model=QueryResponse, tags=["rag"])
    def query_endpoint(payload: QueryRequest, request: Request) -> QueryResponse:
        cfg: Settings = request.app.state.settings
        active_pipeline: RAGPipeline = request.app.state.pipeline
        repo: AppRepository = request.app.state.repository
        history = _resolve_chat_history(payload, repo, cfg)

        result = active_pipeline.run(
            payload.query,
            mode=payload.mode,
            category=payload.category,
            acl_tags=payload.acl_tags,
            top_k=payload.top_k,
            conversation_id=payload.conversation_id,
            chat_history=history,
            enable_rerank=payload.enable_rerank,
        )
        repo.save_trace(result)
        _log_query_event(getattr(request.state, "request_id", ""), result, streamed=False)
        return QueryResponse(**result)

    @app.post("/api/v1/query/stream", tags=["rag"])
    def query_stream_endpoint(payload: QueryRequest, request: Request) -> StreamingResponse:
        cfg: Settings = request.app.state.settings
        active_pipeline: RAGPipeline = request.app.state.pipeline
        repo: AppRepository = request.app.state.repository
        history = _resolve_chat_history(payload, repo, cfg)
        req_id = getattr(request.state, "request_id", "")

        def event_generator() -> Iterator[str]:
            final_result: dict[str, Any] | None = None
            for event in active_pipeline.stream(
                payload.query,
                mode=payload.mode,
                category=payload.category,
                acl_tags=payload.acl_tags,
                top_k=payload.top_k,
                conversation_id=payload.conversation_id,
                chat_history=history,
                enable_rerank=payload.enable_rerank,
            ):
                if event["event"] == "final":
                    final_result = event["data"]
                    repo.save_trace(final_result)
                    _log_query_event(req_id, final_result, streamed=True)
                yield _format_sse(event["event"], event["data"])

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v1/traces", response_model=TraceListResponse, tags=["observability"])
    def list_traces(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> TraceListResponse:
        repo: AppRepository = request.app.state.repository
        traces = repo.list_traces(limit=limit)
        return TraceListResponse(count=len(traces), traces=traces)

    @app.get("/api/v1/eval/latest", response_model=LatestEvalResponse, tags=["evaluation"])
    def latest_eval(request: Request) -> LatestEvalResponse:
        repo: AppRepository = request.app.state.repository
        group_id, runs = repo.latest_eval()
        return LatestEvalResponse(run_group_id=group_id, runs=runs)

    return app


app = create_app()
