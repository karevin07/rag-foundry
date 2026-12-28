"""Transactional idempotent ingestion pipeline into PostgreSQL + pgvector."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from rag_foundry.db.models import Document, DocumentChunk
from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.parser import ParsedDocument, parse_markdown_file

IngestAction = Literal["inserted", "updated", "unchanged"]


@dataclass
class DocumentIngestOutcome:
    """Per-document result of an ingestion run."""

    doc_id: str
    source_path: str
    action: IngestAction
    version: int
    chunks_written: int
    content_hash: str


@dataclass
class IngestSummary:
    """Aggregate summary of an ingestion run."""

    total_documents: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    total_chunks_written: int = 0
    outcomes: list[DocumentIngestOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_documents_from_path(path: Path) -> list[ParsedDocument]:
    """Load and parse a single Markdown file or all *.md files under a directory."""
    if not path.exists():
        raise FileNotFoundError(f"Ingestion path does not exist: {path}")

    if path.is_file():
        return [parse_markdown_file(path, base_dir=path.parent)]

    files = sorted(p for p in path.rglob("*.md") if p.is_file())
    return [parse_markdown_file(file_path, base_dir=path) for file_path in files]


def ingest_documents(
    session: Session,
    documents: Sequence[ParsedDocument],
    embeddings: Embeddings,
    *,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> IngestSummary:
    """Idempotently ingest documents using SHA-256 content hashes and atomic replacement."""
    summary = IngestSummary()

    for doc in documents:
        summary.total_documents += 1
        existing = session.get(Document, doc.doc_id)

        if existing is not None and existing.content_hash == doc.content_hash:
            summary.unchanged += 1
            summary.outcomes.append(
                DocumentIngestOutcome(
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    action="unchanged",
                    version=existing.version,
                    chunks_written=0,
                    content_hash=doc.content_hash,
                )
            )
            continue

        # Ensure source_path uniqueness does not collide with a different doc_id.
        path_owner = session.scalar(select(Document).where(Document.source_path == doc.source_path))
        if path_owner is not None and path_owner.doc_id != doc.doc_id:
            session.execute(delete(Document).where(Document.doc_id == path_owner.doc_id))
            session.flush()

        drafts = chunk_markdown(
            title=doc.title,
            body=doc.body,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        vectors = embeddings.embed_documents([draft.embedding_text for draft in drafts])
        now = datetime.now(timezone.utc)

        if existing is None:
            record = Document(
                doc_id=doc.doc_id,
                title=doc.title,
                source_path=doc.source_path,
                category=doc.category,
                acl_tags=doc.acl_tags,
                content_hash=doc.content_hash,
                version=1,
                doc_metadata=doc.metadata,
                chunk_count=len(drafts),
                created_at=now,
                updated_at=now,
            )
            session.add(record)
            session.flush()
            action: IngestAction = "inserted"
            version = 1
            summary.inserted += 1
        else:
            existing.title = doc.title
            existing.source_path = doc.source_path
            existing.category = doc.category
            existing.acl_tags = doc.acl_tags
            existing.content_hash = doc.content_hash
            existing.version += 1
            existing.doc_metadata = doc.metadata
            existing.chunk_count = len(drafts)
            existing.updated_at = now
            session.execute(delete(DocumentChunk).where(DocumentChunk.doc_id == doc.doc_id))
            session.flush()
            action = "updated"
            version = existing.version
            summary.updated += 1

        chunk_rows = [
            DocumentChunk(
                doc_id=doc.doc_id,
                chunk_index=draft.chunk_index,
                section_path=draft.section_path,
                content=draft.content,
                token_count=draft.token_count,
                content_hash=draft.content_hash,
                category=doc.category,
                acl_tags=doc.acl_tags,
                chunk_metadata={"title": doc.title, "source_path": doc.source_path},
                embedding=vector,
            )
            for draft, vector in zip(drafts, vectors, strict=True)
        ]
        session.add_all(chunk_rows)
        session.flush()

        summary.total_chunks_written += len(chunk_rows)
        summary.outcomes.append(
            DocumentIngestOutcome(
                doc_id=doc.doc_id,
                source_path=doc.source_path,
                action=action,
                version=version,
                chunks_written=len(chunk_rows),
                content_hash=doc.content_hash,
            )
        )

    return summary


def ingest_path(
    session: Session,
    path: Path,
    embeddings: Embeddings,
    *,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> IngestSummary:
    """Load Markdown documents from a file or directory and ingest them atomically."""
    documents = load_documents_from_path(path)
    return ingest_documents(
        session=session,
        documents=documents,
        embeddings=embeddings,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
