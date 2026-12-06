from __future__ import annotations

import os

from rag_chunk_lint.bench import run_bench
from rag_chunk_lint.lint import LintOptions, lint_chunks
from rag_chunk_lint.loaders import load_input

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
BAD = os.path.join(EXAMPLES, "chunks-bad.jsonl")
HANDBOOK = os.path.join(EXAMPLES, "handbook.md")


def test_bad_example_has_every_rule_family():
    chunks, kind = load_input(BAD)
    assert kind == "chunks"
    assert len(chunks) == 13
    result = lint_chunks(chunks, LintOptions(max_tokens=512, min_tokens=24, secrets=True))
    assert {"RCL001", "RCL002", "RCL003", "RCL004", "RCL005", "RCL006", "RCL007", "RCL008"} <= set(
        result.by_code
    )
    assert result.errors >= 4


def test_bad_example_gate_fails():
    chunks, _ = load_input(BAD)
    result = lint_chunks(chunks, LintOptions(secrets=True))
    assert result.errors > 0


def test_handbook_is_clean_with_markdown_strategy():
    chunks, kind = load_input(HANDBOOK, strategy="markdown", chunk_size=300)
    assert kind == "documents"
    result = lint_chunks(chunks, LintOptions(max_tokens=300, min_tokens=16))
    assert result.issues == []


def test_handbook_markdown_beats_fixed():
    with open(HANDBOOK, encoding="utf-8") as handle:
        text = handle.read()
    rows = run_bench([("handbook.md", text)], ["fixed", "markdown"], chunk_size=300, overlap=50)
    by_name = {row.strategy: row for row in rows}
    assert by_name["markdown"].errors == 0
    assert by_name["fixed"].errors > 0


def test_bad_example_has_a_secret():
    chunks, _ = load_input(BAD)
    result = lint_chunks(chunks, LintOptions(secrets=True))
    assert any("AWS access key" in issue.message for issue in result.issues)
