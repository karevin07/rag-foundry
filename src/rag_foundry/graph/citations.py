"""Post-generation inline citation extraction and grounding verification."""

from __future__ import annotations

import re
from typing import Any

from rag_foundry.retrieval.types import RetrievedChunk

CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9][a-zA-Z0-9._-]*#\d+)\]")


def extract_citations(answer: str) -> list[str]:
    """Extract unique citation identifiers ([doc_id#chunk_idx]) in order of appearance."""
    seen: list[str] = []
    for match in CITATION_PATTERN.finditer(answer):
        cid = match.group(1)
        if cid not in seen:
            seen.append(cid)
    return seen


def verify_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    abstained: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Verify every cited [doc_id#chunk_idx] exists in the retrieved chunk set."""
    if abstained:
        return [], 1.0

    chunk_map = {chunk.citation_id: chunk for chunk in retrieved_chunks}
    found = extract_citations(answer)
    if not found:
        return [], 0.0

    results: list[dict[str, Any]] = []
    valid_count = 0
    for citation_id in found:
        chunk = chunk_map.get(citation_id)
        is_valid = chunk is not None
        if is_valid:
            valid_count += 1
        doc_id, chunk_idx_str = citation_id.split("#", maxsplit=1)
        results.append(
            {
                "citation_id": citation_id,
                "doc_id": doc_id,
                "chunk_index": int(chunk_idx_str),
                "section_path": chunk.section_path if chunk else None,
                "valid": is_valid,
            }
        )

    validity = round(valid_count / len(found), 4)
    return results, validity
