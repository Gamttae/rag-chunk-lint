from __future__ import annotations

from rag_chunk_lint.lint import (
    LintOptions,
    gate_failed,
    lint_chunks,
    percentile,
    token_stats,
)
from rag_chunk_lint.models import Chunk
from rag_chunk_lint.tokens import estimate_tokens


def opts(**kwargs) -> LintOptions:
    values = {"max_tokens": 1000, "min_tokens": 0}
    values.update(kwargs)
    return LintOptions(**values)


def chunk(text: str, index: int = 0, source: str = "doc.md") -> Chunk:
    return Chunk(text=text, id=f"{source}#{index}", source=source, index=index)


def test_percentile_empty():
    assert percentile([], 0.5) == 0


def test_percentile_single():
    assert percentile([7], 0.95) == 7


def test_percentile_median_even():
    assert percentile([10, 20, 30, 40], 0.5) == 25


def test_percentile_median_odd():
    assert percentile([1, 2, 3], 0.5) == 2


def test_percentile_edges():
    values = list(range(1, 101))
    assert percentile(values, 0.0) == 1
    assert percentile(values, 1.0) == 100
    assert percentile(values, 0.95) == 95


def test_token_stats():
    chunks = [chunk("a" * 40, 0), chunk("b" * 80, 1), chunk("c" * 20, 2)]
    token_map = {c.id: estimate_tokens(c.text) for c in chunks}
    stats = token_stats(chunks, token_map)
    assert stats.count == 3
    assert stats.minimum == 5
    assert stats.maximum == 20
    assert stats.total == 35
    assert stats.chars == 140


def test_token_stats_empty():
    assert token_stats([], {}).count == 0


def test_lint_clean_chunks():
    chunks = [chunk("A complete sentence that ends properly.", 0)]
    result = lint_chunks(chunks, opts())
    assert result.issues == []
    assert result.errors == 0
    assert result.ok is True


def test_lint_issues_sorted_by_location():
    chunks = [
        chunk("ends without punctuation", 0, "b.md"),
        chunk("```\nunclosed code", 1, "a.md"),
    ]
    result = lint_chunks(chunks, opts())
    assert [issue.source for issue in result.issues] == ["a.md", "b.md"]


def test_lint_counts_by_code():
    chunks = [chunk("", 0), chunk("```\ncode", 1)]
    result = lint_chunks(chunks, opts())
    assert result.by_code["RCL005"] == 1
    assert result.by_code["RCL001"] == 1
    assert result.errors >= 2


def test_disabled_rule_produces_no_findings():
    chunks = [chunk("```\ncode", 0)]
    result = lint_chunks(chunks, opts(disabled=("RCL001",)))
    assert result.issues == []


def test_duplicates_can_be_skipped():
    chunks = [chunk("Same text.", 0), chunk("Same text.", 1)]
    result = lint_chunks(chunks, opts(check_duplicates=False))
    assert result.issues == []


def test_duplicate_finding_present():
    chunks = [chunk("Same text.", 0), chunk("Same text.", 1)]
    result = lint_chunks(chunks, opts())
    assert result.by_code.get("RCL006") == 1


def test_gate_fails_on_errors():
    chunks = [chunk("", 0)]
    result = lint_chunks(chunks, opts())
    assert gate_failed(result) is True


def test_gate_fails_on_near_duplicate_only():
    base = (
        "Retrieval systems reward similarity so duplicated text wins twice in the index "
        "because every copy competes for the same top results."
    )
    chunks = [chunk(base, 0), chunk(base.replace("wins twice", "gets rewarded"), 1)]
    result = lint_chunks(chunks, opts(max_dup_ratio=0.5))
    assert result.errors == 0
    assert any(issue.code == "RCL006" for issue in result.issues)
    assert gate_failed(result) is True


def test_gate_passes_on_clean():
    result = lint_chunks([chunk("A clean sentence.", 0)], opts())
    assert gate_failed(result) is False


def test_sources_are_counted():
    chunks = [chunk("A sentence.", 0, "a.md"), chunk("A sentence.", 0, "b.md")]
    result = lint_chunks(chunks, opts(check_duplicates=False))
    assert result.sources == 2


def test_neighbour_lookup_is_per_source():
    chunks = [chunk("ends without punctuation", 0, "a.md"), chunk("good.", 0, "b.md")]
    result = lint_chunks(chunks, opts())
    messages = [issue.message for issue in result.issues]
    assert any("without terminal punctuation" in message for message in messages)
    assert not any("before the next chunk" in message for message in messages)


def test_tokens_map_is_returned():
    chunks = [chunk("hello world", 0)]
    result = lint_chunks(chunks, opts())
    assert result.tokens_by_chunk["doc.md#0"] == estimate_tokens("hello world")


def test_empty_chunk_list():
    result = lint_chunks([], opts())
    assert result.issues == []
    assert result.tokens.count == 0
    assert gate_failed(result) is False
