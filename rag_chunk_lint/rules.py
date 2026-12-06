"""Lint rules RCL001-RCL008.

Every rule is a pure function over one chunk (plus its neighbours where the rule needs them)
or, for duplicates, over the whole chunk list. Rules return findings; the linter attaches
locations and counts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .models import Chunk
from .tokens import is_cjk

_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_LIST_LINE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_HEADING_LINE = re.compile(r"^\s*#{1,6}\s+")
_END_OK = set(".!?。！？…\"'”’)]}`>")
_END_CUT = set(",;:-—/")

SECRET_PATTERNS = (
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("OpenAI-style API key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "credential assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*['\"]?[^\s'\"]{8,}"
        ),
    ),
)


@dataclass
class Finding:
    code: str
    severity: str
    message: str
    detail: str = ""


def _is_code_chunk(chunk: Chunk) -> bool:
    return bool(_FENCE.match(chunk.text.lstrip("\n")))


def _is_table_chunk(chunk: Chunk) -> bool:
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    return bool(lines) and all(line.strip().startswith("|") for line in lines)


def _is_list_chunk(chunk: Chunk) -> bool:
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    return bool(lines) and all(_LIST_LINE.match(line) for line in lines)


def _is_heading_only(chunk: Chunk) -> bool:
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    return bool(lines) and all(_HEADING_LINE.match(line) for line in lines)


def check_code_fence(chunk: Chunk) -> List[Finding]:
    """RCL001: an odd number of ``` / ~~~ markers means a code block was cut."""
    markers = 0
    for line in chunk.text.splitlines():
        if _FENCE.match(line):
            markers += 1
    if markers % 2 == 0:
        return []
    return [
        Finding(
            "RCL001",
            "error",
            f"unclosed code fence: {markers} fence marker(s) in this chunk",
            "the split cut a fenced code block in half; keep code blocks atomic",
        )
    ]


def check_markdown_table(chunk: Chunk, previous: Optional[Chunk] = None) -> List[Finding]:
    """RCL002: table rows without a header, or a separator row with no header/body."""
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    rows = [line for line in lines if line.strip().startswith("|")]
    if not rows:
        return []
    separators = [line for line in rows if _TABLE_SEPARATOR.match(line.strip())]
    if separators:
        if _TABLE_SEPARATOR.match(rows[0].strip()):
            return [
                Finding(
                    "RCL002",
                    "warning",
                    "table starts with a separator row; the header row is in the previous chunk",
                )
            ]
        if len(rows) <= 2:
            return [Finding("RCL002", "warning", "table has a header but no body rows")]
        return []
    if previous is not None:
        previous_rows = [
            line for line in previous.text.splitlines() if line.strip().startswith("|")
        ]
        if previous_rows:
            return [
                Finding(
                    "RCL002",
                    "warning",
                    "table body without a header: the header row is in the previous chunk",
                )
            ]
    if len(rows) >= 1:
        return [
            Finding(
                "RCL002",
                "warning",
                "table rows without a header/separator row",
                "a Markdown table rendered from this chunk will show as plain text",
            )
        ]
    return []


def check_sentence_cut(
    chunk: Chunk, previous: Optional[Chunk] = None, following: Optional[Chunk] = None
) -> List[Finding]:
    """RCL003: heuristic mid-sentence cut at either edge."""
    if (
        _is_code_chunk(chunk)
        or _is_table_chunk(chunk)
        or _is_list_chunk(chunk)
        or _is_heading_only(chunk)
    ):
        return []
    text = chunk.text.strip()
    if not text:
        return []
    last = text[-1]
    if last not in _END_OK:
        if last in _END_CUT:
            return [
                Finding(
                    "RCL003",
                    "warning",
                    f"chunk ends on {last!r}, which usually means a sentence was cut",
                )
            ]
        if last.isalnum() or is_cjk(last) or last in "%$":
            if following is not None:
                return [
                    Finding(
                        "RCL003",
                        "warning",
                        "chunk ends mid-sentence (no terminal punctuation before the next chunk)",
                    )
                ]
            return [
                Finding(
                    "RCL003",
                    "warning",
                    "chunk ends without terminal punctuation",
                    "the document itself may end abruptly; check the source",
                )
            ]
    first = text[0]
    if first.islower() and previous is not None:
        return [
            Finding(
                "RCL003",
                "warning",
                "chunk starts mid-sentence (lowercase first character)",
            )
        ]
    return []


def check_token_budget(
    chunk: Chunk, tokens: int, max_tokens: int, min_tokens: int
) -> List[Finding]:
    """RCL004: chunk over the embedding budget, or too thin to retrieve well."""
    if max_tokens > 0 and tokens > max_tokens:
        return [
            Finding(
                "RCL004",
                "error",
                f"{tokens} est. tokens > --max-tokens {max_tokens} (over by {tokens - max_tokens})",
            )
        ]
    if min_tokens > 0 and tokens < min_tokens:
        return [
            Finding(
                "RCL004",
                "warning",
                f"{tokens} est. tokens < --min-tokens {min_tokens} (thin chunk)",
            )
        ]
    return []


def check_empty(chunk: Chunk) -> List[Finding]:
    """RCL005: blank, whitespace-only or punctuation-only chunk."""
    if not chunk.text.strip():
        return [Finding("RCL005", "error", "empty chunk (no text)")]
    if not any(char.isalnum() or is_cjk(char) for char in chunk.text):
        return [Finding("RCL005", "error", "punctuation/whitespace-only chunk")]
    return []


def check_heading(chunk: Chunk) -> List[Finding]:
    """RCL007: a chunk that is only a heading, or ends on one."""
    lines = [line for line in chunk.text.splitlines() if line.strip()]
    if not lines:
        return []
    if _is_heading_only(chunk):
        return [
            Finding(
                "RCL007",
                "warning",
                "orphan heading chunk: the heading has no body text",
                "retrieving this chunk returns a title with no content",
            )
        ]
    if _HEADING_LINE.match(lines[-1]) and len(lines) > 1:
        return [
            Finding(
                "RCL007",
                "warning",
                "chunk ends with a heading; its body is in the next chunk",
            )
        ]
    return []


def check_hygiene(chunk: Chunk, secrets: bool = False) -> List[Finding]:
    """RCL008: control characters, broken encoding, and optionally secret-looking strings."""
    findings: List[Finding] = []
    control = sorted({ord(char) for char in chunk.text if ord(char) < 32 and char not in "\n\r\t"})
    if control:
        findings.append(
            Finding(
                "RCL008",
                "warning",
                "control character(s) U+{} in the text".format(
                    ", U+".join(f"{code:04X}" for code in control[:5])
                ),
            )
        )
    if "\ufffd" in chunk.text:
        findings.append(
            Finding(
                "RCL008",
                "warning",
                "replacement character U+FFFD found (text was decoded with a wrong encoding)",
            )
        )
    if secrets:
        for name, pattern in SECRET_PATTERNS:
            if pattern.search(chunk.text):
                findings.append(
                    Finding(
                        "RCL008",
                        "warning",
                        f"possible secret in chunk text: {name} (value not printed)",
                    )
                )
    return findings


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _shingles(text: str) -> Set[str]:
    words = _normalize(text).split()
    if len(words) >= 5:
        return {" ".join(words[index : index + 3]) for index in range(len(words) - 2)}
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[index : index + 3] for index in range(len(compact) - 2)}


def _jaccard(left: Set[str], right: Set[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union = len(left | right)
    return intersection / union if union else 0.0


def find_duplicates(
    chunks: Sequence[Chunk],
    max_ratio: float = 0.9,
    scope: str = "adjacent",
) -> List[Tuple[Chunk, Finding]]:
    """RCL006: exact duplicates globally, near-duplicates by Jaccard shingle overlap."""
    findings: List[Tuple[Chunk, Finding]] = []
    reported: Set[str] = set()
    first_by_text: Dict[str, Chunk] = {}
    for chunk in chunks:
        key = _normalize(chunk.text)
        if not key:
            continue
        first = first_by_text.get(key)
        if first is not None:
            findings.append(
                (
                    chunk,
                    Finding(
                        "RCL006",
                        "error",
                        f"exact duplicate of chunk {first.id} ({first.location})",
                    ),
                )
            )
            reported.add(chunk.id)
            continue
        first_by_text[key] = chunk

    shingles: Dict[str, Set[str]] = {}
    for chunk in chunks:
        if chunk.id in reported or not chunk.text.strip():
            continue
        shingles[chunk.id] = _shingles(chunk.text)

    anchors: Dict[str, List[Chunk]] = {}
    for chunk in chunks:
        anchors.setdefault(chunk.source, []).append(chunk)

    pairs: List[Tuple[Chunk, Chunk]] = []
    if scope == "all":
        for index, left in enumerate(chunks):
            for right in chunks[index + 1 :]:
                pairs.append((left, right))
    else:
        for group in anchors.values():
            for index in range(len(group) - 1):
                pairs.append((group[index], group[index + 1]))

    for left, right in pairs:
        if left.id in reported or right.id in reported:
            continue
        left_shingles = shingles.get(left.id)
        right_shingles = shingles.get(right.id)
        if not left_shingles or not right_shingles:
            continue
        smaller = min(len(left_shingles), len(right_shingles))
        larger = max(len(left_shingles), len(right_shingles))
        if larger and smaller / larger < 0.25:
            continue
        ratio = _jaccard(left_shingles, right_shingles)
        if ratio >= max_ratio:
            findings.append(
                (
                    right,
                    Finding(
                        "RCL006",
                        "warning",
                        f"near-duplicate of chunk {left.id} ({left.location}; "
                        f"Jaccard {ratio:.2f} >= {max_ratio:.2f})",
                    ),
                )
            )
            reported.add(right.id)
    return findings
