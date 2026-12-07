"""Compare chunking strategies on the same documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .chunkers import normalize_strategy
from .eval import QueryItem, RetrievalScore, evaluate_retrieval
from .lint import LintOptions, lint_chunks
from .loaders import chunks_from_documents
from .models import LintResult


@dataclass
class BenchRow:
    strategy: str
    chunks: int = 0
    avg_tokens: float = 0.0
    p50: int = 0
    p95: int = 0
    max_tokens: int = 0
    total_tokens: int = 0
    errors: int = 0
    warnings: int = 0
    by_code: Dict[str, int] = field(default_factory=dict)
    retrieval: Optional[RetrievalScore] = None

    def top_rule(self) -> str:
        if not self.by_code:
            return "-"
        code, count = sorted(self.by_code.items(), key=lambda item: (-item[1], item[0]))[0]
        return f"{code} x{count}"


def run_bench(
    documents: Sequence[Tuple[str, str]],
    strategies: Sequence[str],
    chunk_size: int = 300,
    overlap: int = 0,
    lint_options: LintOptions = None,
    inject_headings: bool = False,
    queries: Optional[Sequence[QueryItem]] = None,
    top_k: int = 3,
) -> List[BenchRow]:
    options = lint_options or LintOptions(max_tokens=chunk_size)
    rows: List[BenchRow] = []
    for strategy in strategies:
        name = normalize_strategy(strategy)
        chunks = chunks_from_documents(
            documents,
            strategy=name,
            chunk_size=chunk_size,
            overlap=overlap,
            inject_headings=inject_headings,
        )
        result: LintResult = lint_chunks(chunks, options)
        rows.append(
            BenchRow(
                strategy=name,
                chunks=len(chunks),
                avg_tokens=result.tokens.mean,
                p50=result.tokens.p50,
                p95=result.tokens.p95,
                max_tokens=result.tokens.maximum,
                total_tokens=result.tokens.total,
                errors=result.errors,
                warnings=result.warnings,
                by_code=dict(result.by_code),
                retrieval=evaluate_retrieval(chunks, queries, top_k) if queries else None,
            )
        )
    return rows
