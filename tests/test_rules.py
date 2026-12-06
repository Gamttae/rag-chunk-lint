from __future__ import annotations

import pytest

from rag_chunk_lint.models import Chunk
from rag_chunk_lint.rules import (
    check_code_fence,
    check_empty,
    check_heading,
    check_hygiene,
    check_markdown_table,
    check_sentence_cut,
    check_token_budget,
    find_duplicates,
)


def chunk(text: str, index: int = 0, source: str = "doc.md", identifier: str = None) -> Chunk:
    return Chunk(
        text=text,
        id=identifier or f"{source}#{index}",
        source=source,
        index=index,
    )


def codes(findings):
    return [finding.code for finding in findings]


# --------------------------------------------------------------------------- RCL001


def test_fence_balanced():
    assert check_code_fence(chunk("```python\nprint(1)\n```")) == []


def test_fence_unclosed():
    findings = check_code_fence(chunk("```python\nprint(1)"))
    assert codes(findings) == ["RCL001"]
    assert findings[0].severity == "error"
    assert "unclosed" in findings[0].message


def test_fence_tilde():
    assert check_code_fence(chunk("~~~\ncode\n~~~")) == []


def test_fence_closing_only():
    assert codes(check_code_fence(chunk("text\n```"))) == ["RCL001"]


def test_fence_absent():
    assert check_code_fence(chunk("plain text")) == []


# --------------------------------------------------------------------------- RCL002


def test_table_complete():
    text = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert check_markdown_table(chunk(text)) == []


def test_table_rows_without_header():
    findings = check_markdown_table(chunk("| a | b |\n| 1 | 2 |"))
    assert codes(findings) == ["RCL002"]
    assert "without a header" in findings[0].message


def test_table_separator_first():
    findings = check_markdown_table(chunk("| --- | --- |\n| 1 | 2 |"))
    assert "starts with a separator" in findings[0].message


def test_table_header_without_rows():
    findings = check_markdown_table(chunk("| a | b |\n| --- | --- |"))
    assert "no body rows" in findings[0].message


def test_table_continuation_is_named():
    previous = chunk("| a | b |\n| --- | --- |\n| 1 | 2 |")
    findings = check_markdown_table(chunk("| 3 | 4 |", index=1), previous)
    assert "previous chunk" in findings[0].message


def test_table_not_a_table():
    assert check_markdown_table(chunk("a | b is just prose")) == []


# --------------------------------------------------------------------------- RCL003


def test_sentence_cut_at_end():
    findings = check_sentence_cut(chunk("The pipeline starts with a loader"), None, chunk("x", 1))
    assert codes(findings) == ["RCL003"]
    assert "mid-sentence" in findings[0].message


def test_sentence_cut_on_comma():
    findings = check_sentence_cut(chunk("The pipeline starts,"), None, chunk("x", 1))
    assert "usually means" in findings[0].message


def test_sentence_end_is_fine():
    assert (
        check_sentence_cut(chunk("The pipeline starts with a loader."), None, chunk("x", 1)) == []
    )


@pytest.mark.parametrize("ending", ["?", "!", "。", "…", ")", "```"])
def test_sentence_end_characters(ending):
    assert check_sentence_cut(chunk("text" + ending), None, chunk("x", 1)) == []


def test_sentence_starts_lowercase():
    findings = check_sentence_cut(
        chunk("for the next stage runs."), chunk("before", 0), chunk("after", 2)
    )
    assert codes(findings) == ["RCL003"]
    assert "starts mid-sentence" in findings[0].message


def test_last_chunk_without_punctuation():
    findings = check_sentence_cut(chunk("text without punctuation"), None, None)
    assert "without terminal punctuation" in findings[0].message


def test_sentence_rule_skips_code():
    assert check_sentence_cut(chunk("```\nunclosed"), None, chunk("x", 1)) == []


def test_sentence_rule_skips_table():
    assert check_sentence_cut(chunk("| a | b |\n| 1 | 2 |"), None, chunk("x", 1)) == []


def test_sentence_rule_skips_list():
    assert check_sentence_cut(chunk("- first item\n- second item"), None, chunk("x", 1)) == []


def test_sentence_rule_skips_heading_only():
    assert check_sentence_cut(chunk("## Heading"), None, chunk("x", 1)) == []


# --------------------------------------------------------------------------- RCL004


def test_token_budget_over():
    findings = check_token_budget(chunk("x"), 600, max_tokens=512, min_tokens=24)
    assert findings[0].severity == "error"
    assert "over by 88" in findings[0].message


def test_token_budget_under():
    findings = check_token_budget(chunk("x"), 10, max_tokens=512, min_tokens=24)
    assert findings[0].severity == "warning"
    assert "thin chunk" in findings[0].message


def test_token_budget_ok():
    assert check_token_budget(chunk("x"), 100, max_tokens=512, min_tokens=24) == []


def test_token_budget_upper_bound_disabled():
    assert check_token_budget(chunk("x"), 600, max_tokens=0, min_tokens=1) == []


# --------------------------------------------------------------------------- RCL005


def test_empty_chunk():
    assert codes(check_empty(chunk(""))) == ["RCL005"]


def test_whitespace_chunk():
    assert "empty" in check_empty(chunk(" \n\t "))[0].message


def test_punctuation_only_chunk():
    findings = check_empty(chunk("... --- ..."))
    assert "punctuation" in findings[0].message


def test_normal_chunk_is_fine():
    assert check_empty(chunk("hello")) == []
    assert check_empty(chunk("가")) == []


# --------------------------------------------------------------------------- RCL007


def test_orphan_heading():
    findings = check_heading(chunk("## Troubleshooting"))
    assert codes(findings) == ["RCL007"]
    assert "orphan" in findings[0].message


def test_multiple_headings_only():
    assert codes(check_heading(chunk("## A\n### B"))) == ["RCL007"]


def test_heading_with_body():
    assert check_heading(chunk("## A\n\nBody text.")) == []


def test_chunk_ending_with_heading():
    findings = check_heading(chunk("Body text.\n\n## Next section"))
    assert "ends with a heading" in findings[0].message


# --------------------------------------------------------------------------- RCL008


def test_control_character():
    findings = check_hygiene(chunk("bad \x00 byte"))
    assert "control character" in findings[0].message
    assert "U+0000" in findings[0].message


def test_replacement_character():
    findings = check_hygiene(chunk("broken \ufffd text"))
    assert "U+FFFD" in findings[0].message


def test_secret_disabled_by_default():
    assert check_hygiene(chunk("AKIAIOSFODNN7EXAMPLE"), secrets=False) == []


def test_aws_key_detected():
    findings = check_hygiene(chunk("key AKIAIOSFODNN7EXAMPLE here"), secrets=True)
    assert "AWS access key" in findings[0].message
    assert "AKIA" not in findings[0].message


def test_private_key_detected():
    findings = check_hygiene(chunk("-----BEGIN RSA PRIVATE KEY-----"), secrets=True)
    assert "private key" in findings[0].message


def test_password_assignment_detected():
    findings = check_hygiene(chunk("password=Sup3rSecretValue99"), secrets=True)
    assert "credential assignment" in findings[0].message
    assert "Sup3rSecretValue99" not in findings[0].message


def test_github_and_slack_tokens_detected():
    github = check_hygiene(chunk("token ghp_" + "a" * 36), secrets=True)
    slack = check_hygiene(chunk("token xoxb-1234567890-abcdefghij"), secrets=True)
    assert github and slack


def test_plain_text_has_no_hygiene_issues():
    assert check_hygiene(chunk("Password policy is documented."), secrets=True) == []


# --------------------------------------------------------------------------- RCL006


def test_exact_duplicate():
    chunks = [chunk("Same text.", 0), chunk("Same text.", 1)]
    findings = find_duplicates(chunks)
    assert len(findings) == 1
    assert findings[0][1].severity == "error"
    assert "exact duplicate" in findings[0][1].message


def test_exact_duplicate_ignores_case_and_whitespace():
    chunks = [chunk("Same   Text.", 0), chunk("same text.", 1)]
    assert len(find_duplicates(chunks)) == 1


def test_near_duplicate_adjacent():
    base = (
        "Retrieval systems reward similarity so duplicated text wins twice in the index "
        "because every copy competes for the same top results."
    )
    variant = base.replace("wins twice", "gets rewarded twice")
    findings = find_duplicates([chunk(base, 0), chunk(variant, 1)], max_ratio=0.6)
    assert findings
    assert "near-duplicate" in findings[0][1].message


def test_distinct_chunks_are_not_duplicates():
    chunks = [
        chunk("A completely different opening sentence about loading documents.", 0),
        chunk("Numbers, dates and tables need their own careful treatment in retrieval.", 1),
    ]
    assert find_duplicates(chunks, max_ratio=0.9) == []


def test_duplicate_scope_all_finds_non_adjacent():
    base = (
        "The loader reads every markdown file normalises whitespace and removes navigation "
        "blocks before the chunker sees the document."
    )
    filler = (
        "Evaluation needs twenty real questions with known answers and a marked passage for "
        "each one before you spend money on embeddings."
    )
    chunks = [chunk(base, 0), chunk(filler, 1), chunk(base + " Extra.", 2)]
    assert find_duplicates(chunks, max_ratio=0.9, scope="adjacent") == []
    assert find_duplicates(chunks, max_ratio=0.9, scope="all")


def test_empty_chunks_are_not_duplicates():
    chunks = [chunk("", 0), chunk("   ", 1)]
    assert find_duplicates(chunks) == []
