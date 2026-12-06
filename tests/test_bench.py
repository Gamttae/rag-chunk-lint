from __future__ import annotations

import os

import pytest

from rag_chunk_lint.bench import run_bench
from rag_chunk_lint.lint import LintOptions
from rag_chunk_lint.report import bench_json

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
HANDBOOK = os.path.join(EXAMPLES, "handbook.md")


def handbook_text() -> str:
    with open(HANDBOOK, encoding="utf-8") as handle:
        return handle.read()


def test_run_bench_returns_one_row_per_strategy():
    rows = run_bench(
        [("handbook.md", handbook_text())],
        ["fixed", "sentence", "markdown", "recursive"],
        chunk_size=300,
        overlap=50,
    )
    assert [row.strategy for row in rows] == ["fixed", "sentence", "markdown", "recursive"]
    assert all(row.chunks > 0 for row in rows)


def test_markdown_avoids_the_issues_fixed_and_sentence_hit():
    rows = run_bench(
        [("handbook.md", handbook_text())],
        ["fixed", "sentence", "markdown"],
        chunk_size=300,
        overlap=50,
    )
    by_name = {row.strategy: row for row in rows}
    assert by_name["markdown"].errors == 0
    assert by_name["fixed"].errors + by_name["fixed"].warnings > 0
    assert by_name["fixed"].by_code.get("RCL003", 0) > 0


def test_rows_carry_token_statistics():
    rows = run_bench([("handbook.md", handbook_text())], ["markdown"], chunk_size=300)
    row = rows[0]
    assert row.chunks == 9
    assert row.p50 <= row.p95 <= row.max_tokens
    assert row.total_tokens >= row.max_tokens


def test_inject_headings_changes_texts():
    paragraph = "word " * 60
    document = "# Guide\n\n## Long section\n\n" + "\n\n".join([paragraph] * 3)
    base = run_bench([("d.md", document)], ["markdown"], chunk_size=50, inject_headings=False)
    injected = run_bench([("d.md", document)], ["markdown"], chunk_size=50, inject_headings=True)
    assert injected[0].chunks > 1
    assert base[0].total_tokens < injected[0].total_tokens


def test_bench_json_shape():
    rows = run_bench([("handbook.md", handbook_text())], ["fixed", "markdown"], chunk_size=300)
    payload = bench_json(rows, HANDBOOK, 300, 50, 300, version="0.1.0")
    assert payload["tool"] == "rag-chunk-lint"
    assert payload["chunk_size"] == 300
    assert [entry["strategy"] for entry in payload["strategies"]] == ["fixed", "markdown"]
    assert payload["strategies"][0]["by_code"]


def test_bench_uses_max_tokens_for_rcl004():
    rows = run_bench(
        [("handbook.md", handbook_text())],
        ["fixed"],
        chunk_size=50,
        lint_options=LintOptions(max_tokens=50, min_tokens=0),
    )
    assert rows[0].by_code.get("RCL004", 0) > 0


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        run_bench([("d.txt", "text")], ["semantic"], chunk_size=100)


def test_empty_document_list():
    rows = run_bench([], ["markdown"], chunk_size=100)
    assert rows[0].chunks == 0
