"""Command-line interface for rag-chunk-lint."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from . import __version__
from .bench import run_bench
from .chunkers import STRATEGIES
from .eval import DEFAULT_TOP_K, QueryItem, load_queries
from .lint import LintOptions, gate_failed, lint_chunks
from .loaders import InputError, load_documents, load_input
from .models import parse_rule_codes
from .report import bench_json, lint_json, render_bench, render_bench_markdown, render_lint

COMMANDS = ("lint", "bench")

EPILOG = """examples:
  rag-chunk-lint chunks.jsonl
  rag-chunk-lint chunks.jsonl --check
  rag-chunk-lint docs/ --strategy markdown --chunk-size 400 --max-tokens 500
  rag-chunk-lint chunks.jsonl --secrets --limit 0
  rag-chunk-lint bench handbook.md --strategies fixed,sentence,markdown,recursive
  rag-chunk-lint bench handbook.md --queries queries.jsonl --top-k 5
  rag-chunk-lint bench docs/ --chunk-size 300 --overlap 50 --json

exit codes:
  0  report produced and the lint gate passed
  2  --check gate failed (errors, or duplicate chunks)
  3  input could not be read or an argument value was invalid
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-lint",
        description=(
            "Lint RAG chunks for broken code fences, split tables, mid-sentence cuts, token "
            "budget overflow and duplicate bloat, or benchmark chunking strategies on raw docs."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="{lint,bench}")

    lint_parser = subparsers.add_parser("lint", help="lint chunks or chunk raw documents (default)")
    _add_common_input(lint_parser)
    lint_parser.add_argument("--check", action="store_true", help="exit 2 when the gate fails")
    lint_parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    lint_parser.add_argument(
        "--limit",
        type=int,
        default=50,
        metavar="N",
        help="issues to print; 0 prints all (default 50)",
    )
    _add_lint_options(lint_parser, default_overlap=0)

    bench_parser = subparsers.add_parser(
        "bench", help="compare chunking strategies on raw documents"
    )
    bench_parser.add_argument("path", help=".md/.txt file or a directory of documents")
    bench_parser.add_argument(
        "--strategies",
        default=",".join(STRATEGIES),
        metavar="LIST",
        help="comma-separated strategies (default: {})".format(",".join(STRATEGIES)),
    )
    bench_parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        metavar="N",
        help="target tokens per chunk (default 300)",
    )
    bench_parser.add_argument(
        "--overlap", type=int, default=50, metavar="N", help="overlap tokens (default 50)"
    )
    bench_parser.add_argument(
        "--inject-headings",
        action="store_true",
        help="prepend the Markdown heading path to follow-up chunks of a section",
    )
    bench_parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    bench_parser.add_argument(
        "--markdown", action="store_true", help="emit a Markdown table instead of text"
    )
    bench_parser.add_argument(
        "--queries",
        metavar="PATH",
        help=(
            "evaluate retrieval quality with a .jsonl/.json query set: "
            '[{"query": "...", "expected": "..." | ["..."], "keywords": ["..."]}]'
        ),
    )
    bench_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"chunks retrieved per query for Recall@k (default: {DEFAULT_TOP_K})",
    )
    bench_parser.add_argument(
        "--glob",
        default="*.md,*.markdown,*.txt",
        metavar="PATTERNS",
        help="comma-separated globs for directory input (default: *.md,*.markdown,*.txt)",
    )
    _add_lint_options(bench_parser, default_overlap=50, for_bench=True)
    return parser


def _add_common_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", help=".jsonl/.json chunks, or .md/.txt document file/directory")
    parser.add_argument(
        "--strategy",
        choices=("auto",) + STRATEGIES,
        default="auto",
        help=(
            "chunking strategy for raw documents "
            "(default: auto - markdown for .md, recursive otherwise)"
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        metavar="N",
        help="target tokens per chunk when chunking raw documents (default 300)",
    )
    parser.add_argument(
        "--glob",
        default="*.md,*.markdown,*.txt",
        metavar="PATTERNS",
        help="comma-separated globs for directory input (default: *.md,*.markdown,*.txt)",
    )


def _add_lint_options(
    parser: argparse.ArgumentParser, default_overlap: int, for_bench: bool = False
) -> None:
    if not for_bench:
        parser.add_argument(
            "--overlap",
            type=int,
            default=default_overlap,
            metavar="N",
            help="overlap tokens when chunking raw documents (default 0)",
        )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=0 if for_bench else 512,
        metavar="N",
        help="RCL004 upper bound in estimated tokens (default: chunk size for bench, 512 for lint)",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=16 if for_bench else 24,
        metavar="N",
        help=f"RCL004 lower bound in estimated tokens (default: {16 if for_bench else 24})",
    )
    parser.add_argument(
        "--max-dup-ratio",
        type=float,
        default=0.9,
        metavar="R",
        help="RCL006 Jaccard threshold for near-duplicates (default 0.9)",
    )
    parser.add_argument(
        "--dup-scope",
        choices=("adjacent", "all"),
        default="adjacent",
        help="compare neighbouring chunks only, or every pair (default: adjacent)",
    )
    parser.add_argument(
        "--secrets",
        action="store_true",
        help="enable secret-looking-string checks in RCL008 (values are never printed)",
    )
    parser.add_argument(
        "--disable",
        action="append",
        default=[],
        metavar="RCL00X",
        help="disable a rule code (repeatable, comma-separated allowed)",
    )


def _globs(value: str) -> Sequence[str]:
    patterns = [part.strip() for part in value.split(",") if part.strip()]
    return patterns or ("*.md", "*.markdown", "*.txt")


def _lint_options(args: argparse.Namespace) -> LintOptions:
    disabled = parse_rule_codes(",".join(args.disable))
    return LintOptions(
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        max_dup_ratio=args.max_dup_ratio,
        dup_scope=args.dup_scope,
        secrets=args.secrets,
        disabled=disabled,
    )


def _cmd_lint(args: argparse.Namespace) -> int:
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        raise ValueError("--overlap must be >= 0 and smaller than --chunk-size")
    chunks, kind = load_input(
        args.path,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        globs=_globs(args.glob),
    )
    options = _lint_options(args)
    result = lint_chunks(chunks, options)
    if args.json:
        payload = lint_json(
            result, args.path, kind, options, version=__version__, strategy=args.strategy
        )
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(
            render_lint(
                result,
                args.path,
                kind=kind,
                options=options,
                limit=args.limit,
                strategy=args.strategy,
            )
            + "\n"
        )
    if args.check:
        failed = gate_failed(result)
        if not args.json:
            if failed:
                reasons = (
                    ", ".join(result.gate_reasons) if result.gate_reasons else "duplicate chunks"
                )
                sys.stdout.write(f"Result: FAIL - {reasons}\n")
            else:
                sys.stdout.write("Result: PASS - no errors or duplicate chunks\n")
        return 2 if failed else 0
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.json and args.markdown:
        raise ValueError("use only one of --json / --markdown")
    strategies = [part.strip() for part in args.strategies.split(",") if part.strip()]
    if not strategies:
        raise ValueError("--strategies is empty")
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")
    options = _lint_options(args)
    max_tokens = args.max_tokens if args.max_tokens > 0 else args.chunk_size
    options.max_tokens = max_tokens
    queries: List[QueryItem] = load_queries(args.queries) if args.queries else []
    documents = load_documents(args.path, _globs(args.glob))
    rows = run_bench(
        documents,
        strategies,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        lint_options=options,
        inject_headings=args.inject_headings,
        queries=queries,
        top_k=args.top_k,
    )
    if args.json:
        payload = bench_json(
            rows,
            args.path,
            args.chunk_size,
            args.overlap,
            max_tokens,
            version=__version__,
            query_path=args.queries,
        )
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    elif args.markdown:
        sys.stdout.write(
            render_bench_markdown(
                rows,
                args.path,
                args.chunk_size,
                args.overlap,
                inject_headings=args.inject_headings,
                max_tokens=max_tokens,
                query_path=args.queries,
            )
            + "\n"
        )
    else:
        sys.stdout.write(
            render_bench(
                rows,
                args.path,
                args.chunk_size,
                args.overlap,
                inject_headings=args.inject_headings,
                max_tokens=max_tokens,
                query_path=args.queries,
            )
            + "\n"
        )
    return 0


def _normalized_argv(argv: List[str]) -> List[str]:
    if not argv:
        return argv
    first = argv[0]
    if first in COMMANDS or first in ("-h", "--help", "--version"):
        return argv
    if first.startswith("-"):
        return argv
    return ["lint"] + argv


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalized_argv(argv))
    try:
        if args.command == "lint":
            return _cmd_lint(args)
        if args.command == "bench":
            if args.path.lower().endswith((".jsonl", ".json")):
                raise InputError(
                    "bench needs raw documents (.md/.txt or a directory), not pre-chunked records"
                )
            return _cmd_bench(args)
    except (InputError, ValueError) as exc:
        sys.stderr.write(f"rag-chunk-lint: error: {exc}\n")
        return 3
    parser.print_help(sys.stderr)
    return 3
