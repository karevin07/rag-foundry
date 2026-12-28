"""Typer CLI for migrations, ingestion, querying, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from alembic.config import Config as AlembicConfig

from alembic import command as alembic_command
from rag_foundry.config import get_settings
from rag_foundry.db.session import create_session_factory, session_scope
from rag_foundry.eval.runner import (
    EvalModeName,
    format_comparison_table,
    run_comparison,
    run_evaluation,
)
from rag_foundry.graph.workflow import RAGPipeline, persist_query_trace
from rag_foundry.ingestion.pipeline import ingest_path
from rag_foundry.providers.embeddings import build_embeddings
from rag_foundry.providers.llm import build_chat_model
from rag_foundry.retrieval.hybrid import PgVectorHybridRetriever
from rag_foundry.retrieval.reranker import build_reranker
from rag_foundry.retrieval.types import RetrievalMode

app = typer.Typer(
    name="rag-foundry",
    help="RAG Foundry CLI: migrate, ingest, query, and evaluate technical documentation.",
    no_args_is_help=True,
)


def _build_runtime():
    settings = get_settings()
    engine, session_factory = create_session_factory(settings.database_url)
    embeddings = build_embeddings(settings)
    chat_model = build_chat_model(settings)
    retriever = PgVectorHybridRetriever(
        session_factory=session_factory,
        embeddings=embeddings,
        rrf_k=settings.rrf_k,
    )
    reranker = build_reranker(settings, chat_model=chat_model)
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        chat_model=chat_model,
        reranker=reranker,
    )
    return settings, engine, session_factory, embeddings, pipeline


@app.command("migrate")
def migrate_command(
    revision: Annotated[str, typer.Argument(help="Target Alembic revision.")] = "head",
) -> None:
    """Apply Alembic database migrations."""
    alembic_ini = Path("alembic.ini")
    if not alembic_ini.exists():
        raise typer.BadParameter("alembic.ini not found in current working directory.")
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    alembic_command.upgrade(cfg, revision)
    typer.echo(f"Migrated database to revision: {revision}")


@app.command("ingest")
def ingest_command(
    path: Annotated[Path, typer.Argument(help="Markdown file or directory to ingest.")] = Path(
        "data/sample_docs"
    ),
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit JSON ingestion summary.")
    ] = False,
) -> None:
    """Idempotently ingest Markdown documentation into PostgreSQL + pgvector."""
    settings = get_settings()
    engine, session_factory = create_session_factory(settings.database_url)
    embeddings = build_embeddings(settings)
    try:
        with session_scope(session_factory) as session:
            summary = ingest_path(
                session=session,
                path=path,
                embeddings=embeddings,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
    finally:
        engine.dispose()

    if json_output:
        typer.echo(json.dumps(summary.to_dict(), indent=2))
    else:
        typer.echo(
            f"Ingested {summary.total_documents} doc(s): "
            f"inserted={summary.inserted}, updated={summary.updated}, "
            f"unchanged={summary.unchanged}, chunks_written={summary.total_chunks_written}"
        )


@app.command("query")
def query_command(
    question: Annotated[str, typer.Argument(help="Question to answer.")],
    mode: Annotated[
        RetrievalMode, typer.Option("--mode", help="hybrid_rrf | vector_only | fts_only")
    ] = "hybrid_rrf",
    acl: Annotated[
        list[str] | None, typer.Option("--acl", help="Caller ACL tag (repeatable).")
    ] = None,
    category: Annotated[
        str | None, typer.Option("--category", help="Optional category filter.")
    ] = None,
    top_k: Annotated[int | None, typer.Option("--top-k", help="Top-K chunks.")] = None,
    conversation_id: Annotated[
        str | None, typer.Option("--conversation-id", help="Optional conversation session ID.")
    ] = None,
    rerank: Annotated[
        bool, typer.Option("--rerank/--no-rerank", help="Enable rerank_evidence stage.")
    ] = True,
    persist: Annotated[
        bool, typer.Option("--persist/--no-persist", help="Persist trace to query_traces.")
    ] = True,
    json_output: Annotated[bool, typer.Option("--json", help="Emit full JSON output.")] = False,
) -> None:
    """Run a single Corrective RAG query against PostgreSQL + pgvector."""
    settings, engine, session_factory, _embeddings, pipeline = _build_runtime()
    acl_tags = acl if acl else ["public"]
    chat_history: list[dict[str, str]] = []
    try:
        if conversation_id:
            from rag_foundry.api.repository import PostgresRepository

            repo = PostgresRepository(
                settings=settings,
                session_factory=session_factory,
                embeddings=_embeddings,
            )
            chat_history = repo.get_conversation_history(
                conversation_id, limit=settings.conversation_history_turns
            )
        result = pipeline.run(
            question,
            mode=mode,
            category=category,
            acl_tags=acl_tags,
            top_k=top_k,
            conversation_id=conversation_id,
            chat_history=chat_history,
            enable_rerank=rerank,
        )
        if persist:
            with session_scope(session_factory) as session:
                persist_query_trace(session, result)
    finally:
        engine.dispose()

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return

    typer.echo(result["answer"])
    typer.echo("")
    if result.get("standalone_query") and result["standalone_query"] != result["query"]:
        typer.echo(f"standalone_query={result['standalone_query']}")
    typer.echo(
        f"mode={result['retrieval_mode']} rerank={result['rerank_enabled']} "
        f"abstained={result['abstained']} citation_validity={result['citation_validity']:.2f} "
        f"retries={result['retry_count']} latency_ms={result['total_latency_ms']:.2f}"
    )
    typer.echo(f"node_path={' -> '.join(result['node_path'])}")


@app.command("eval")
def eval_command(
    mode: Annotated[
        EvalModeName,
        typer.Option("--mode", help="vector_only | fts_only | hybrid_rrf | hybrid_rrf_rerank"),
    ] = "hybrid_rrf_rerank",
    compare: Annotated[
        bool,
        typer.Option(
            "--compare",
            help="Compare vector_only, fts_only, hybrid_rrf, and hybrid_rrf_rerank.",
        ),
    ] = False,
    dataset: Annotated[Path, typer.Option("--dataset", help="Path to golden dataset JSON.")] = Path(
        "eval/golden_dataset.json"
    ),
    top_k: Annotated[int, typer.Option("--top-k", help="Top-K cutoff.")] = 5,
    output: Annotated[
        Path | None, typer.Option("--output", help="Optional path to write JSON report.")
    ] = None,
    persist: Annotated[
        bool, typer.Option("--persist/--no-persist", help="Persist metrics into eval_runs.")
    ] = True,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit JSON report to stdout.")
    ] = False,
) -> None:
    """Run automated RAG evaluation and optionally compare all retrieval modes."""
    _settings, engine, session_factory, _embeddings, pipeline = _build_runtime()
    try:
        if persist:
            with session_scope(session_factory) as session:
                if compare:
                    payload = run_comparison(pipeline, dataset, top_k=top_k, session=session)
                    runs = payload["runs"]
                else:
                    single = run_evaluation(
                        pipeline, dataset, mode=mode, top_k=top_k, session=session
                    )
                    payload = {"run_group_id": single["run_group_id"], "runs": [single]}
                    runs = [single]
        else:
            if compare:
                payload = run_comparison(pipeline, dataset, top_k=top_k, session=None)
                runs = payload["runs"]
            else:
                single = run_evaluation(pipeline, dataset, mode=mode, top_k=top_k, session=None)
                payload = {"run_group_id": single["run_group_id"], "runs": [single]}
                runs = [single]
    finally:
        engine.dispose()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(format_comparison_table(runs))
        typer.echo(f"\nrun_group_id={payload['run_group_id']} persisted={persist}")


@app.command("export-demo")
def export_demo_command(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory for static demo bundle.")
    ] = Path("_site"),
    docs: Annotated[Path, typer.Option("--docs", help="Path to Markdown corpus directory.")] = Path(
        "data/sample_docs"
    ),
    dataset: Annotated[Path, typer.Option("--dataset", help="Path to golden dataset JSON.")] = Path(
        "eval/golden_dataset.json"
    ),
    top_k: Annotated[int, typer.Option("--top-k", help="Top-K cutoff for eval summary.")] = 5,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON export summary.")] = False,
) -> None:
    """Export an offline static mock demo site for GitHub Pages (no PostgreSQL required)."""
    from rag_foundry.demo_export import export_static_demo

    summary = export_static_demo(
        output_dir=output,
        docs_path=docs,
        dataset_path=dataset,
        top_k=top_k,
    )
    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        size_kb = summary["snapshot_bytes"] / 1024.0
        typer.echo(
            f"Exported static demo to {summary['output_dir']}: "
            f"docs={summary['document_count']}, chunks={summary['chunk_count']}, "
            f"eval_modes={len(summary['eval_modes'])}, "
            f"seed_traces={summary['seed_trace_count']}, "
            f"snapshot={size_kb:.1f} KiB"
        )


def main() -> None:
    """Console entry point."""
    app()


if __name__ == "__main__":
    main()
