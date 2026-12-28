"""Structure-aware Markdown chunker preserving heading hierarchy and fenced code blocks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


@dataclass(frozen=True)
class ChunkDraft:
    """Draft chunk ready for embedding and database insertion."""

    chunk_index: int
    section_path: str
    content: str
    token_count: int
    content_hash: str
    embedding_text: str


@dataclass
class _Section:
    section_path: str
    blocks: list[str]


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _hash_chunk(section_path: str, content: str) -> str:
    payload = f"{section_path}\n{content}".encode()
    return hashlib.sha256(payload).hexdigest()


def _split_into_sections(title: str, body: str) -> list[_Section]:
    """Split Markdown body by H1-H4 headings while ignoring '#' inside fenced code blocks."""
    heading_stack: dict[int, str] = {}
    sections: list[_Section] = []
    current_blocks: list[str] = []
    current_lines: list[str] = []
    active_fence: str | None = None

    def flush_block() -> None:
        nonlocal current_lines
        text = "\n".join(current_lines).strip()
        if text:
            current_blocks.append(text)
        current_lines = []

    def current_path() -> str:
        if not heading_stack:
            return title
        ordered = [heading_stack[level] for level in sorted(heading_stack)]
        return " > ".join(ordered)

    def flush_section() -> None:
        nonlocal current_blocks
        flush_block()
        if current_blocks:
            sections.append(_Section(section_path=current_path(), blocks=current_blocks))
            current_blocks = []

    for line in body.replace("\r\n", "\n").split("\n"):
        fence_match = _FENCE_RE.match(line.strip())
        if fence_match:
            marker = fence_match.group(1)[0]
            if active_fence is None:
                active_fence = marker
            elif active_fence == marker:
                active_fence = None
            current_lines.append(line)
            continue

        if active_fence is None:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush_section()
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                heading_stack[level] = heading_text
                for deeper in [k for k in heading_stack if k > level]:
                    del heading_stack[deeper]
                continue

            if not line.strip():
                flush_block()
                continue

        current_lines.append(line)

    flush_section()
    return sections


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Return the trailing overlap slice aligned on a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    candidate = text[-overlap_chars:]
    # Trim partial leading word if there is whitespace inside the slice.
    first_space = candidate.find(" ")
    if first_space != -1 and first_space < len(candidate) - 1:
        candidate = candidate[first_space + 1 :]
    return candidate.strip()


def _split_oversized_block(block: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single block longer than chunk_size on word boundaries with overlap."""
    if len(block) <= chunk_size:
        return [block]

    parts: list[str] = []
    start = 0
    length = len(block)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = block.rfind(" ", start, end)
            if split_at > start + chunk_size // 3:
                end = split_at
        piece = block[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - chunk_overlap)
        space_after = block.find(" ", next_start, end)
        if space_after != -1 and space_after + 1 < end:
            next_start = space_after + 1
        start = next_start
    return parts


def chunk_markdown(
    title: str,
    body: str,
    *,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[ChunkDraft]:
    """Chunk Markdown content by heading section with paragraph packing and tail overlap."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    sections = _split_into_sections(title=title, body=body)
    drafts: list[ChunkDraft] = []
    chunk_index = 0

    for section in sections:
        expanded_blocks: list[str] = []
        for block in section.blocks:
            expanded_blocks.extend(_split_oversized_block(block, chunk_size, chunk_overlap))

        current_parts: list[str] = []
        current_len = 0

        def emit(parts: list[str], section_path: str = section.section_path) -> None:
            nonlocal chunk_index
            content = "\n\n".join(parts).strip()
            if not content:
                return
            embedding_text = f"{title} | {section_path}\n{content}"
            drafts.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    section_path=section_path,
                    content=content,
                    token_count=_estimate_tokens(content),
                    content_hash=_hash_chunk(section_path, content),
                    embedding_text=embedding_text,
                )
            )
            chunk_index += 1

        for block in expanded_blocks:
            sep_len = 2 if current_parts else 0
            if current_parts and current_len + sep_len + len(block) > chunk_size:
                previous_text = "\n\n".join(current_parts)
                emit(current_parts)
                overlap = _tail_overlap(previous_text, chunk_overlap)
                if overlap and len(overlap) + 2 + len(block) <= chunk_size:
                    current_parts = [overlap, block]
                    current_len = len(overlap) + 2 + len(block)
                else:
                    current_parts = [block]
                    current_len = len(block)
            else:
                current_parts.append(block)
                current_len += sep_len + len(block)

        if current_parts:
            emit(current_parts)

    return drafts
