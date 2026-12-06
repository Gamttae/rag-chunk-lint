from __future__ import annotations

import pytest

from rag_chunk_lint.chunkers import (
    STRATEGIES,
    chunk_text,
    normalize_strategy,
    pack_units,
    parse_markdown,
)
from rag_chunk_lint.tokens import estimate_tokens

MARKDOWN = """# Title

Intro paragraph that explains the document.

## Section A

| name | value |
| --- | --- |
| one | 1 |
| two | 2 |

```python
print("hello")
```

## Section B

- first item
- second item
"""


def test_strategies_are_stable():
    assert STRATEGIES == ("fixed", "sentence", "markdown", "recursive")


@pytest.mark.parametrize("name", ["fixed", "sentence", "markdown", "recursive", " FIXED "])
def test_normalize_strategy(name):
    assert normalize_strategy(name) in STRATEGIES


def test_normalize_strategy_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_strategy("semantic")


def test_chunk_text_dispatches():
    for strategy in STRATEGIES:
        drafts = chunk_text("One sentence. Two sentence.", strategy, chunk_size=10)
        assert drafts
        assert all(draft.text.strip() for draft in drafts)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_text_gives_no_chunks(strategy):
    assert chunk_text("   \n\n ", strategy) == []


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("text", overlap=-1)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("text", strategy="semantic")


def test_fixed_splits_by_character_budget():
    drafts = chunk_text("a" * 120, "fixed", chunk_size=10)
    assert len(drafts) == 3
    assert all(len(draft.text) == 40 for draft in drafts)


def test_fixed_overlap_repeats_the_tail():
    drafts = chunk_text("a" * 120, "fixed", chunk_size=10, overlap=5)
    assert len(drafts) == 5
    assert drafts[1].text.startswith("a" * 20)
    assert drafts[-1].text.endswith("a" * 20)


def test_fixed_short_text_is_one_chunk():
    drafts = chunk_text("short text", "fixed", chunk_size=100)
    assert len(drafts) == 1


def test_sentence_keeps_sentences_whole():
    text = "First sentence here. Second sentence here. Third sentence here."
    drafts = chunk_text(text, "sentence", chunk_size=6)
    assert len(drafts) == 3
    assert all(draft.text.endswith(".") for draft in drafts)


def test_sentence_overlap_carries_a_sentence():
    text = "Aaa bbb ccc. Ddd eee fff. Ggg hhh iii."
    drafts = chunk_text(text, "sentence", chunk_size=7, overlap=3)
    assert len(drafts) >= 2
    assert drafts[1].text.startswith("Ddd")


def test_sentence_without_punctuation_is_one_chunk():
    drafts = chunk_text("no punctuation at all", "sentence", chunk_size=10)
    assert len(drafts) == 1


def test_markdown_keeps_heading_with_section():
    drafts = chunk_text(MARKDOWN, "markdown", chunk_size=200)
    assert drafts[0].text.startswith("# Title")
    section = [draft for draft in drafts if "## Section A" in draft.text][0]
    assert section.headings == ("Title", "Section A")


def test_markdown_keeps_table_whole():
    drafts = chunk_text(MARKDOWN, "markdown", chunk_size=200)
    table_chunks = [draft for draft in drafts if "| name | value |" in draft.text]
    assert len(table_chunks) == 1
    assert "| one | 1 |" in table_chunks[0].text
    assert "| two | 2 |" in table_chunks[0].text


def test_markdown_keeps_code_fence_whole():
    drafts = chunk_text(MARKDOWN, "markdown", chunk_size=200)
    code = [draft for draft in drafts if "```python" in draft.text][0]
    assert code.text.count("```") == 2
    assert 'print("hello")' in code.text


def test_markdown_oversized_code_block_is_not_split():
    block = "```\n" + "\n".join(f"line {i}" for i in range(200)) + "\n```"
    drafts = chunk_text(block, "markdown", chunk_size=20)
    assert len(drafts) == 1
    assert drafts[0].text.count("```") == 2
    assert estimate_tokens(drafts[0].text) > 20


def test_markdown_keeps_list_whole():
    drafts = chunk_text(MARKDOWN, "markdown", chunk_size=200)
    listing = [draft for draft in drafts if "- first item" in draft.text][0]
    assert "- second item" in listing.text


def test_markdown_orphan_heading_is_its_own_chunk():
    drafts = chunk_text("# Title\n\n## Empty\n\n## Next\n\nBody text.", "markdown", chunk_size=100)
    texts = [draft.text for draft in drafts]
    assert "# Title" in texts
    assert "## Empty" in texts


def test_markdown_injects_heading_path_on_follow_up_chunks():
    paragraph = "word " * 40
    text = "# Doc\n\n## Long\n\n" + paragraph + "\n\n" + paragraph + "\n\n" + paragraph
    drafts = chunk_text(text, "markdown", chunk_size=45, inject_headings=True)
    assert len(drafts) > 1
    assert drafts[0].text.startswith("# Doc")
    assert any(draft.text.startswith("Doc > Long\n\n") for draft in drafts[1:])


def test_parse_markdown_returns_sections():
    sections = parse_markdown(MARKDOWN)
    headings = [section[0] for section in sections]
    assert ("Title",) in headings
    assert ("Title", "Section A") in headings
    assert ("Title", "Section B") in headings


def test_recursive_packs_paragraphs():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
    drafts = chunk_text(text, "recursive", chunk_size=13)
    assert len(drafts) == 2
    assert "First paragraph" in drafts[0].text


def test_recursive_hard_splits_a_long_word():
    drafts = chunk_text("x" * 400, "recursive", chunk_size=5)
    assert len(drafts) > 1
    assert "".join(draft.text for draft in drafts) == "x" * 400


def test_pack_units_joins_small_units():
    chunks = pack_units(["aaaa ", "bbbb ", "cccc "], 5)
    assert chunks == ["aaaa bbbb cccc"]


def test_pack_units_keeps_oversized_unit_alone():
    chunks = pack_units(["a" * 100, "b"], 5)
    assert chunks[0] == "a" * 100
    assert chunks[1] == "b"


def test_pack_units_respects_separator():
    chunks = pack_units(["one", "two"], 100, separator="\n\n")
    assert chunks == ["one\n\ntwo"]


def test_pack_units_empty_input():
    assert pack_units([], 10) == []


def test_sentence_drafts_have_no_headings():
    drafts = chunk_text("A sentence. Another sentence.", "sentence", chunk_size=20)
    assert all(draft.headings == () for draft in drafts)
