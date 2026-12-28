"""Unit tests for Markdown frontmatter parsing, hashing, and structure-aware chunking."""

from rag_foundry.ingestion.chunker import chunk_markdown
from rag_foundry.ingestion.parser import parse_markdown_document


def test_parse_frontmatter_and_hash_determinism() -> None:
    raw = """---
doc_id: Demo-Doc_1
title: Demo Architecture
category: Architecture
acl_tags: [Engineering, Public, public]
owner: core-team
---

# Ignored H1 because frontmatter sets title

Some body text.
"""
    doc_a = parse_markdown_document(raw, source_path="demo.md")
    doc_b = parse_markdown_document(raw, source_path="demo.md")

    assert doc_a.doc_id == "demo-doc_1"
    assert doc_a.title == "Demo Architecture"
    assert doc_a.category == "architecture"
    assert doc_a.acl_tags == ["engineering", "public"]
    assert doc_a.metadata == {"owner": "core-team"}
    assert doc_a.content_hash == doc_b.content_hash

    mutated = parse_markdown_document(raw + "\nExtra line.", source_path="demo.md")
    assert mutated.content_hash != doc_a.content_hash


def test_chunk_preserves_section_path_and_ignores_code_fence_headings() -> None:
    body = """# Top Title

Intro paragraph.

## Deployment

### Helm Configuration

```yaml
# This comment must NOT become a heading
replicaCount: 3
## Neither should this
```

After code block notes.

## Recovery

Rollback instructions.
"""
    chunks = chunk_markdown("Top Title", body, chunk_size=350, chunk_overlap=60)
    paths = [chunk.section_path for chunk in chunks]

    assert "Top Title" in paths
    assert "Top Title > Deployment > Helm Configuration" in paths
    assert "Top Title > Recovery" in paths
    assert not any("This comment" in path for path in paths)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_overlap_carries_context_across_splits() -> None:
    para_a = "Alpha service retries transient errors with exponential backoff and jitter. " * 4
    para_b = "Beta service consumes dead letter topics after schema validation failures. " * 4
    chunks = chunk_markdown(
        "Overlap Doc",
        f"## Section\n\n{para_a}\n\n{para_b}",
        chunk_size=420,
        chunk_overlap=80,
    )

    assert len(chunks) >= 2
    assert "jitter" in chunks[0].content
    assert "jitter" in chunks[1].content
