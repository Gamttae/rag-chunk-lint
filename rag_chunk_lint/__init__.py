"""rag-chunk-lint: zero-dependency RAG chunk quality linter and chunker benchmark."""

from .eval import QueryItem, RetrievalScore, evaluate_retrieval, load_queries
from .lint import LintOptions, gate_failed, lint_chunks, percentile
from .loaders import InputError, load_input
from .models import RULES, Chunk, Issue, LintResult, TokenStats
from .tokens import count_tokens, estimate_tokens

__version__ = "0.1.1"

__all__ = [
    "Chunk",
    "InputError",
    "Issue",
    "LintOptions",
    "LintResult",
    "QueryItem",
    "RULES",
    "RetrievalScore",
    "TokenStats",
    "__version__",
    "count_tokens",
    "estimate_tokens",
    "evaluate_retrieval",
    "gate_failed",
    "lint_chunks",
    "load_input",
    "load_queries",
    "percentile",
]
