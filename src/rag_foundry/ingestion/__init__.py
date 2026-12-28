"""Idempotent Markdown parsing, structure-aware chunking, and ingestion pipeline."""

from rag_foundry.ingestion.chunker import ChunkDraft, chunk_markdown
from rag_foundry.ingestion.parser import (
    ParsedDocument,
    parse_markdown_document,
    parse_markdown_file,
)
from rag_foundry.ingestion.pipeline import (
    DocumentIngestOutcome,
    IngestSummary,
    ingest_documents,
    ingest_path,
    load_documents_from_path,
)

__all__ = [
    "ChunkDraft",
    "DocumentIngestOutcome",
    "IngestSummary",
    "ParsedDocument",
    "chunk_markdown",
    "ingest_documents",
    "ingest_path",
    "load_documents_from_path",
    "parse_markdown_document",
    "parse_markdown_file",
]
