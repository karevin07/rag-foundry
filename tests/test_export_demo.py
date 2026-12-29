"""Tests for offline static demo bundle export (GitHub Pages)."""

import json
from pathlib import Path

from typer.testing import CliRunner

from rag_foundry.cli import app
from rag_foundry.demo_export import export_static_demo

runner = CliRunner()


def test_export_static_demo_structure_and_snapshot(tmp_path: Path) -> None:
    output_dir = tmp_path / "_site"
    summary = export_static_demo(output_dir=output_dir)

    assert summary["document_count"] == 13
    assert summary["chunk_count"] == 65
    assert summary["eval_modes"] == [
        "vector_only",
        "fts_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    ]
    assert summary["seed_trace_count"] >= 3
    assert summary["snapshot_bytes"] < 512 * 1024

    for rel_path in (
        ".nojekyll",
        "index.html",
        "static/styles.css",
        "static/app.js",
        "static/demo_engine.js",
        "demo-data/snapshot.json",
    ):
        target = output_dir / rel_path
        assert target.exists(), f"Missing exported asset: {rel_path}"
        if rel_path != ".nojekyll":
            assert target.stat().st_size > 0, f"Empty exported asset: {rel_path}"

    html = (output_dir / "index.html").read_text(encoding="utf-8")
    assert '"/static/' not in html
    assert "'/static/" not in html
    assert "./static/styles.css" in html
    assert "./static/demo_engine.js" in html
    assert "./static/app.js" in html
    assert "window.RAG_FOUNDRY_STATIC_DEMO = true" in html

    demo_js = (output_dir / "static/demo_engine.js").read_text(encoding="utf-8")
    assert "./demo-data/snapshot.json" in demo_js
    assert "/api/v1/" not in demo_js

    snapshot = json.loads((output_dir / "demo-data/snapshot.json").read_text(encoding="utf-8"))
    meta = snapshot["meta"]
    assert meta["mode"] == "static_demo"
    assert meta["document_count"] == 13
    assert meta["chunk_count"] == 65
    assert meta["llm_provider"] == "mock"
    assert meta["embedding_provider"] == "mock"

    assert len(snapshot["documents"]) == 13
    assert len(snapshot["chunks"]) == 65
    required_chunk_keys = {
        "doc_id",
        "title",
        "chunk_index",
        "section_path",
        "content",
        "category",
        "acl_tags",
        "term_counts",
        "section_terms",
        "embed_terms",
        "concepts",
    }
    for chunk in snapshot["chunks"]:
        assert required_chunk_keys.issubset(chunk.keys())

    lexicon = snapshot["lexicon"]
    assert len(lexicon["stopwords"]) > 20
    assert len(lexicon["brand_noise_words"]) > 10
    assert len(lexicon["concept_groups"]) >= 10
    chunk_ids = {c["citation_id"] for c in snapshot["chunks"]}
    assert set(snapshot["chunk_zh_summaries"].keys()) == chunk_ids

    eval_runs = snapshot["eval_latest"]["runs"]
    assert [r["mode"] for r in eval_runs] == [
        "vector_only",
        "fts_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    ]
    assert all(r["dataset_size"] == 28 for r in eval_runs)
    assert all("cases" not in r for r in eval_runs)

    seed_traces = snapshot["seed_traces"]
    assert len(seed_traces) >= 3
    assert any(not t["abstained"] for t in seed_traces)
    assert any(t["abstained"] for t in seed_traces)


def test_export_demo_cli_json_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "site"
    result = runner.invoke(
        app,
        ["export-demo", "--output", str(output_dir), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["document_count"] == 13
    assert payload["chunk_count"] == 65
    assert (output_dir / "demo-data/snapshot.json").exists()
    assert (output_dir / ".nojekyll").exists()
