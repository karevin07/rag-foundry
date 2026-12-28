"""Markdown frontmatter parser and deterministic SHA-256 content hashing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized representation of a Markdown technical document."""

    doc_id: str
    title: str
    source_path: str
    category: str
    acl_tags: list[str]
    body: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_doc_id(raw: str) -> str:
    slug = _SLUG_CLEAN_RE.sub("-", raw.strip().lower()).strip("-")
    return slug or "document"


def _normalize_acl_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        tags = [item.strip().lower() for item in raw.split(",") if item.strip()]
    elif isinstance(raw, list):
        tags = [str(item).strip().lower() for item in raw if str(item).strip()]
    else:
        tags = []
    deduped = sorted(set(tags))
    return deduped or ["public"]


def compute_document_hash(
    *,
    title: str,
    category: str,
    acl_tags: list[str],
    metadata: dict[str, Any],
    body: str,
) -> str:
    """Compute a deterministic SHA-256 content hash for idempotent ingestion checks."""
    canonical = {
        "title": title.strip(),
        "category": category.strip().lower(),
        "acl_tags": sorted(set(acl_tags)),
        "metadata": metadata,
        "body": body.replace("\r\n", "\n").strip(),
    }
    encoded = json.dumps(
        canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_markdown_document(
    raw_text: str,
    source_path: str,
    *,
    override_doc_id: str | None = None,
    override_title: str | None = None,
    override_category: str | None = None,
    override_acl_tags: list[str] | None = None,
    override_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Parse optional YAML frontmatter and body into a normalized ParsedDocument."""
    normalized_text = raw_text.replace("\r\n", "\n").lstrip("\ufeff")
    frontmatter: dict[str, Any] = {}
    body = normalized_text

    match = _FRONTMATTER_RE.match(normalized_text)
    if match:
        loaded = yaml.safe_load(match.group(1))
        if isinstance(loaded, dict):
            frontmatter = loaded
        body = match.group(2)

    body = body.strip()
    stem = Path(source_path).stem

    doc_id = _normalize_doc_id(str(override_doc_id or frontmatter.get("doc_id") or stem))

    title_match = _H1_RE.search(body)
    fallback_title = title_match.group(1).strip() if title_match else stem.replace("_", " ").title()
    title = str(override_title or frontmatter.get("title") or fallback_title).strip()

    category = str(override_category or frontmatter.get("category") or "general").strip().lower()
    acl_tags = _normalize_acl_tags(
        override_acl_tags if override_acl_tags is not None else frontmatter.get("acl_tags")
    )

    reserved_keys = {"doc_id", "title", "category", "acl_tags"}
    metadata = {k: v for k, v in frontmatter.items() if k not in reserved_keys}
    if override_metadata:
        metadata.update(override_metadata)
    # Ensure metadata values are JSON-serializable strings/primitives.
    metadata = json.loads(json.dumps(metadata, default=str))

    content_hash = compute_document_hash(
        title=title,
        category=category,
        acl_tags=acl_tags,
        metadata=metadata,
        body=body,
    )

    return ParsedDocument(
        doc_id=doc_id,
        title=title,
        source_path=source_path,
        category=category,
        acl_tags=acl_tags,
        body=body,
        content_hash=content_hash,
        metadata=metadata,
    )


def parse_markdown_file(file_path: Path, *, base_dir: Path | None = None) -> ParsedDocument:
    """Read a Markdown file from disk using a portable relative source path when possible."""
    raw_text = file_path.read_text(encoding="utf-8")
    if base_dir is not None:
        try:
            source_path = file_path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            source_path = file_path.name
    else:
        source_path = file_path.name
    return parse_markdown_document(raw_text, source_path=source_path)
