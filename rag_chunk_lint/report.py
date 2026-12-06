"""Text and JSON reports for ``lint`` and ``bench``."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .lint import LintOptions
from .models import LintResult, rule_name
from .tokens import CJK_CHARS_PER_TOKEN, OTHER_CHARS_PER_TOKEN

TOOL = "rag-chunk-lint"


def commas(value: int) -> str:
    return f"{value:,}"


def _table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: Sequence[str]
) -> List[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def format_row(cells: Sequence[str]) -> str:
        parts = []
        for index, cell in enumerate(cells):
            parts.append(
                cell.rjust(widths[index]) if aligns[index] == "right" else cell.ljust(widths[index])
            )
        return "  ".join(parts).rstrip()

    lines = [format_row(headers)]
    for row in rows:
        lines.append(format_row(row))
    return lines


def _token_line(result: LintResult) -> str:
    stats = result.tokens
    return (
        f"min {commas(stats.minimum)}   p50 {commas(stats.p50)}   p95 {commas(stats.p95)}   "
        f"max {commas(stats.maximum)}   mean {stats.mean:.1f}   total {commas(stats.total)}"
    )


def render_lint(
    result: LintResult,
    path: str,
    kind: str = "chunks",
    options: LintOptions = None,
    limit: int = 50,
    strategy: str = "auto",
) -> str:
    options = options or LintOptions()
    lines: List[str] = []
    header = f"{path}  ({commas(len(result.chunks))} chunks from {commas(result.sources)} source(s)"
    if kind == "documents":
        header += f", chunked with {strategy}"
    header += ")"
    lines.append(header)
    lines.append("")

    lines.append("Token length (estimate)")
    lines.append("  " + _token_line(result))
    lines.append("")

    lines.append("Rules")
    if not result.issues:
        lines.append("  clean - no issues found")
    else:
        rows = []
        for code in sorted(result.by_code):
            severity = _severity_for(code, result)
            rows.append([code, severity, commas(result.by_code[code]), rule_name(code)])
        lines.extend(
            _table(["code", "severity", "count", "rule"], rows, ["left", "left", "right", "left"])
        )
    lines.append("")

    lines.append(f"Issues ({commas(result.errors)} error(s), {commas(result.warnings)} warning(s))")
    if not result.issues:
        lines.append("  (none)")
    else:
        shown = result.issues if limit <= 0 else result.issues[:limit]
        for issue in shown:
            label = issue.chunk_id if issue.chunk_id != issue.location else issue.location
            lines.append(f"  {issue.severity.upper():<7} {label:<22} {issue.code}  {issue.message}")
            if issue.detail:
                lines.append("  {:<7} {:<22} {}  {}".format("", "", "", issue.detail))
        hidden = len(result.issues) - len(shown)
        if hidden > 0:
            lines.append(f"  ... {commas(hidden)} more issue(s); use --limit 0 to list all")
    lines.append("")
    lines.append(
        f"Token estimate: CJK {CJK_CHARS_PER_TOKEN} chars/token, "
        f"everything else {OTHER_CHARS_PER_TOKEN} chars/token"
    )
    return "\n".join(lines)


def _severity_for(code: str, result: LintResult) -> str:
    severities = {issue.severity for issue in result.issues if issue.code == code}
    if len(severities) > 1:
        return "mixed"
    return severities.pop() if severities else "-"


def render_bench(
    rows: Sequence[Any],
    path: str,
    chunk_size: int,
    overlap: int,
    inject_headings: bool = False,
    max_tokens: int = 0,
) -> str:
    lines: List[str] = []
    title = f"{path}  (chunk size {chunk_size} est. tokens, overlap {overlap}"
    if inject_headings:
        title += ", heading path prepended"
    title += ")"
    lines.append("Strategy comparison  " + title)
    lines.append("")
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                row.strategy,
                commas(row.chunks),
                f"{row.avg_tokens:.1f}",
                commas(row.p50),
                commas(row.p95),
                commas(row.max_tokens),
                commas(row.total_tokens),
                commas(row.errors),
                commas(row.warnings),
                row.top_rule(),
            ]
        )
    lines.extend(
        _table(
            [
                "strategy",
                "chunks",
                "avg tok",
                "p50",
                "p95",
                "max",
                "total",
                "errors",
                "warn",
                "top rule",
            ],
            table_rows,
            [
                "left",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "right",
                "left",
            ],
        )
    )
    lines.append("")
    if max_tokens:
        lines.append(f"RCL004 compares chunk size against --max-tokens {max_tokens}.")
    lines.append(
        f"Token estimate: CJK {CJK_CHARS_PER_TOKEN} chars/token, "
        f"everything else {OTHER_CHARS_PER_TOKEN} chars/token"
    )
    return "\n".join(lines)


def issue_to_dict(issue) -> Dict[str, Any]:
    return {
        "code": issue.code,
        "rule": rule_name(issue.code),
        "severity": issue.severity,
        "chunk_id": issue.chunk_id,
        "source": issue.source,
        "index": issue.index,
        "location": issue.location,
        "message": issue.message,
        "detail": issue.detail,
    }


def lint_json(
    result: LintResult,
    path: str,
    kind: str,
    options: LintOptions,
    version: str = "0.0.0",
    strategy: str = "auto",
) -> Dict[str, Any]:
    return {
        "tool": TOOL,
        "version": version,
        "path": path,
        "input": kind,
        "strategy": strategy if kind == "documents" else None,
        "summary": {
            "chunks": len(result.chunks),
            "sources": result.sources,
            "tokens": result.tokens.to_dict(),
            "issues": {
                "errors": result.errors,
                "warnings": result.warnings,
                "by_code": dict(result.by_code),
            },
        },
        "issues": [issue_to_dict(issue) for issue in result.issues],
        "options": {
            "max_tokens": options.max_tokens,
            "min_tokens": options.min_tokens,
            "max_dup_ratio": options.max_dup_ratio,
            "dup_scope": options.dup_scope,
            "secrets": options.secrets,
            "disabled": list(options.disabled),
        },
    }


def bench_json(
    rows: Sequence[Any],
    path: str,
    chunk_size: int,
    overlap: int,
    max_tokens: int,
    version: str = "0.0.0",
) -> Dict[str, Any]:
    return {
        "tool": TOOL,
        "version": version,
        "path": path,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "max_tokens": max_tokens,
        "strategies": [
            {
                "strategy": row.strategy,
                "chunks": row.chunks,
                "avg_tokens": round(row.avg_tokens, 2),
                "p50": row.p50,
                "p95": row.p95,
                "max_tokens": row.max_tokens,
                "total_tokens": row.total_tokens,
                "errors": row.errors,
                "warnings": row.warnings,
                "by_code": dict(row.by_code),
            }
            for row in rows
        ],
    }
