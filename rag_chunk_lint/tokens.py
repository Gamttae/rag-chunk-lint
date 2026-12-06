"""Token estimates without a tokenizer.

The tool needs a stable, dependency-free proxy for "how many tokens will this cost to embed
and fit in a context window". It uses the same rough constants many RAG pipelines assume:

* CJK ideographs, kana and hangul: about **1.5 characters per token**
* everything else (letters, digits, punctuation, code): about **4 characters per token**

Whitespace is free. The estimate is intentionally conservative for English prose and close
enough for Korean/Japanese/Chinese text; it is labelled ``est.`` everywhere it is printed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CJK_CHARS_PER_TOKEN = 1.5
OTHER_CHARS_PER_TOKEN = 4.0

_CJK_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x2E80, 0x2FDF),  # CJK radicals
    (0x3000, 0x303F),  # CJK punctuation
    (0x3040, 0x30FF),  # Hiragana / Katakana
    (0x3130, 0x318F),  # Hangul compatibility Jamo
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xA960, 0xA97F),  # Hangul Jamo extended A
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFE30, 0xFE4F),  # CJK compatibility forms
    (0xFF00, 0xFFEF),  # Halfwidth / fullwidth forms
    (0x20000, 0x2FA1F),  # CJK extensions B-F
)


def is_cjk(char: str) -> bool:
    code = ord(char)
    for start, end in _CJK_RANGES:
        if start <= code <= end:
            return True
    return False


@dataclass(frozen=True)
class TokenCount:
    tokens: int
    cjk: int
    other: int


def count_tokens(text: str) -> TokenCount:
    """Estimate tokens and return the CJK / non-CJK character split behind the number."""
    cjk = 0
    other = 0
    for char in text:
        if char.isspace():
            continue
        if is_cjk(char):
            cjk += 1
        else:
            other += 1
    if cjk == 0 and other == 0:
        return TokenCount(0, 0, 0)
    raw = cjk / CJK_CHARS_PER_TOKEN + other / OTHER_CHARS_PER_TOKEN
    return TokenCount(max(1, int(math.ceil(raw))), cjk, other)


def estimate_tokens(text: str) -> int:
    return count_tokens(text).tokens


def tokens_to_chars(tokens: int, sample: str = "") -> int:
    """Approximate a token budget in characters for ``sample`` (defaults to 4 chars/token)."""
    if tokens <= 0:
        return 0
    ratio = OTHER_CHARS_PER_TOKEN
    if sample:
        count = count_tokens(sample)
        if count.tokens:
            ratio = len(sample) / count.tokens
    return max(1, int(round(tokens * ratio)))
