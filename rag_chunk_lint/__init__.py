"""rag-chunk-lint: zero-dependency RAG chunk quality linter and chunker benchmark."""

from .lint import LintOptions, gate_failed, lint_chunks, percentile
from .loaders import InputError, load_input
from .models import RULES, Chunk, Issue, LintResult, TokenStats
from .tokens import count_tokens, estimate_tokens

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "InputError",
    "Issue",
    "LintOptions",
    "LintResult",
    "RULES",
    "TokenStats",
    "__version__",
    "count_tokens",
    "estimate_tokens",
    "gate_failed",
    "lint_chunks",
    "load_input",
    "percentile",
]
