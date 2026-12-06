"""Run the rules over a chunk list and aggregate the result."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .models import Chunk, Issue, LintResult, TokenStats
from .rules import (
    Finding,
    check_code_fence,
    check_empty,
    check_heading,
    check_hygiene,
    check_markdown_table,
    check_sentence_cut,
    check_token_budget,
    find_duplicates,
)
from .tokens import estimate_tokens

DUP_CODE = "RCL006"


@dataclass
class LintOptions:
    max_tokens: int = 512
    min_tokens: int = 24
    max_dup_ratio: float = 0.9
    dup_scope: str = "adjacent"  # "adjacent" | "all"
    secrets: bool = False
    disabled: Tuple[str, ...] = ()
    check_duplicates: bool = True

    def enabled(self, code: str) -> bool:
        return code not in self.disabled


def percentile(values: Sequence[int], fraction: float) -> int:
    """Linear-interpolated percentile (fraction in 0..1)."""
    if not values:
        return 0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return int(round(ordered[lower] * (1 - weight) + ordered[upper] * weight))


def token_stats(chunks: Sequence[Chunk], token_map: Dict[str, int]) -> TokenStats:
    values = [token_map[chunk.id] for chunk in chunks]
    if not values:
        return TokenStats()
    return TokenStats(
        count=len(values),
        total=sum(values),
        minimum=min(values),
        p50=percentile(values, 0.50),
        p95=percentile(values, 0.95),
        maximum=max(values),
        mean=sum(values) / len(values),
        chars=sum(len(chunk.text) for chunk in chunks),
    )


def lint_chunks(chunks: Sequence[Chunk], options: Optional[LintOptions] = None) -> LintResult:
    options = options or LintOptions()
    token_map = {chunk.id: estimate_tokens(chunk.text) for chunk in chunks}

    neighbours: Dict[str, Tuple[Optional[Chunk], Optional[Chunk]]] = {}
    groups: Dict[str, List[Chunk]] = {}
    for chunk in chunks:
        groups.setdefault(chunk.source, []).append(chunk)
    for group in groups.values():
        for position, chunk in enumerate(group):
            previous = group[position - 1] if position > 0 else None
            following = group[position + 1] if position + 1 < len(group) else None
            neighbours[chunk.id] = (previous, following)

    issues: List[Issue] = []
    for chunk in chunks:
        tokens = token_map[chunk.id]
        previous, following = neighbours.get(chunk.id, (None, None))
        findings: List[Finding] = []

        if options.enabled("RCL005"):
            findings.extend(check_empty(chunk))
        if options.enabled("RCL004"):
            findings.extend(
                check_token_budget(chunk, tokens, options.max_tokens, options.min_tokens)
            )
        if options.enabled("RCL001"):
            findings.extend(check_code_fence(chunk))
        if options.enabled("RCL002"):
            findings.extend(check_markdown_table(chunk, previous))
        if options.enabled("RCL003"):
            findings.extend(check_sentence_cut(chunk, previous, following))
        if options.enabled("RCL007"):
            findings.extend(check_heading(chunk))
        if options.enabled("RCL008"):
            findings.extend(check_hygiene(chunk, secrets=options.secrets))

        for finding in findings:
            issues.append(
                Issue(
                    code=finding.code,
                    severity=finding.severity,
                    chunk_id=chunk.id,
                    source=chunk.source,
                    index=chunk.index,
                    message=finding.message,
                    detail=finding.detail,
                )
            )

    if options.enabled(DUP_CODE) and options.check_duplicates:
        for chunk, finding in find_duplicates(
            chunks, max_ratio=options.max_dup_ratio, scope=options.dup_scope
        ):
            issues.append(
                Issue(
                    code=finding.code,
                    severity=finding.severity,
                    chunk_id=chunk.id,
                    source=chunk.source,
                    index=chunk.index,
                    message=finding.message,
                    detail=finding.detail,
                )
            )

    issues.sort(key=lambda issue: (issue.source, issue.index, issue.code, issue.message))
    by_code: Dict[str, int] = {}
    for issue in issues:
        by_code[issue.code] = by_code.get(issue.code, 0) + 1
    errors = sum(1 for issue in issues if issue.severity == "error")
    warnings = sum(1 for issue in issues if issue.severity == "warning")

    gate_reasons: List[str] = []
    if errors:
        gate_reasons.append(f"{errors} error(s)")
    duplicate_issues = [issue for issue in issues if issue.code == DUP_CODE]
    duplicates_of_gate = [issue for issue in duplicate_issues if issue.severity == "error"]
    if duplicates_of_gate:
        gate_reasons.append(f"{len(duplicates_of_gate)} exact duplicate chunk(s)")

    return LintResult(
        chunks=list(chunks),
        issues=issues,
        tokens=token_stats(chunks, token_map),
        sources=len(groups),
        by_code=by_code,
        errors=errors,
        warnings=warnings,
        gate_reasons=gate_reasons,
        tokens_by_chunk=token_map,
    )


def gate_failed(result: LintResult, check_duplicates: bool = True) -> bool:
    """``--check`` gate: any error-severity issue, or a duplicate finding."""
    if result.errors:
        return True
    if check_duplicates and any(issue.code == DUP_CODE for issue in result.issues):
        return True
    return False


def summarize_issue_counts(issues: Iterable[Issue]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for issue in issues:
        counts[issue.code] = counts.get(issue.code, 0) + 1
    return counts
