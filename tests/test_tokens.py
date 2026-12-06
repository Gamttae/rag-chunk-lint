from __future__ import annotations

import pytest

from rag_chunk_lint.tokens import (
    count_tokens,
    estimate_tokens,
    is_cjk,
    tokens_to_chars,
)


def test_ascii_estimate_uses_four_chars_per_token():
    assert estimate_tokens("abcd" * 10) == 10


def test_whitespace_is_free():
    assert estimate_tokens("a b c d") == estimate_tokens("abcd")


@pytest.mark.parametrize("text", ["가나다", "漢字漢", "あいう"])
def test_cjk_estimate_uses_one_and_a_half_chars_per_token(text):
    assert estimate_tokens(text) == 2


def test_mixed_text_adds_both_parts():
    # 3 CJK chars -> 2 tokens, 4 ASCII chars -> 1 token, total 3.
    assert estimate_tokens("가나다abcd") == 3


def test_empty_text_is_zero():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n\t ") == 0


def test_punctuation_only_is_one_token():
    assert estimate_tokens("...") == 1


def test_count_tokens_reports_the_split():
    count = count_tokens("가a")
    assert count.cjk == 1
    assert count.other == 1
    assert count.tokens == 1


def test_is_cjk_ranges():
    assert is_cjk("가")
    assert is_cjk("漢")
    assert is_cjk("あ")
    assert not is_cjk("A")
    assert not is_cjk("1")
    assert not is_cjk(" ")


def test_tokens_to_chars_defaults_to_four():
    assert tokens_to_chars(10) == 40
    assert tokens_to_chars(0) == 0


def test_tokens_to_chars_follows_cjk_ratio():
    chars = tokens_to_chars(10, "가나다라마바사아자차")
    assert 12 <= chars <= 16
    assert chars < tokens_to_chars(10)
