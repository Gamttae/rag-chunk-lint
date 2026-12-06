"""Core data types shared by loaders, chunkers, rules and reporters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class Chunk:
    """One retrieval unit, either loaded from a file or produced by a built-in chunker."""

    text: str
    id: str
    source: str
    index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    headings: Tuple[str, ...] = ()

    @property
    def location(self) -> str:
        return f"{self.source}#{self.index}"


@dataclass
class ChunkDraft:
    """A chunker's output before ids/positions are assigned."""

    text: str
    headings: Tuple[str, ...] = ()


@dataclass
class Issue:
    """One lint finding on one chunk."""

    code: str
    severity: str  # "error" | "warning"
    chunk_id: str
    source: str
    index: int
    message: str
    detail: str = ""

    @property
    def location(self) -> str:
        return f"{self.source}#{self.index}"


RULES: Dict[str, Tuple[str, str]] = {
    # code: (short name, default severity)
    "RCL001": ("code-fence", "error"),
    "RCL002": ("markdown-table", "warning"),
    "RCL003": ("mid-sentence-cut", "warning"),
    "RCL004": ("token-budget", "error"),
    "RCL005": ("empty-chunk", "error"),
    "RCL006": ("duplicate-chunk", "warning"),
    "RCL007": ("orphan-heading", "warning"),
    "RCL008": ("content-hygiene", "warning"),
}


def rule_name(code: str) -> str:
    return RULES.get(code, (code.lower(), "warning"))[0]


def default_severity(code: str) -> str:
    return RULES.get(code, ("", "warning"))[1]


@dataclass
class TokenStats:
    count: int = 0
    total: int = 0
    minimum: int = 0
    p50: int = 0
    p95: int = 0
    maximum: int = 0
    mean: float = 0.0
    chars: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunks": self.count,
            "total": self.total,
            "min": self.minimum,
            "p50": self.p50,
            "p95": self.p95,
            "max": self.maximum,
            "mean": round(self.mean, 2),
            "chars": self.chars,
        }


@dataclass
class LintResult:
    chunks: list
    issues: list
    tokens: TokenStats
    sources: int = 0
    by_code: Dict[str, int] = field(default_factory=dict)
    errors: int = 0
    warnings: int = 0
    gate_reasons: list = field(default_factory=list)
    tokens_by_chunk: Dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.issues

    def issues_for(self, code: str) -> list:
        return [issue for issue in self.issues if issue.code == code]


def parse_rule_codes(value: Optional[str]) -> Tuple[str, ...]:
    """Parse ``RCL001,RCL003`` or ``RCL001`` into a tuple of known rule codes."""
    if not value:
        return ()
    codes = []
    for part in value.replace(" ", ",").split(","):
        code = part.strip().upper()
        if not code:
            continue
        if code not in RULES:
            raise ValueError(f"unknown rule code: {code}")
        codes.append(code)
    return tuple(codes)
