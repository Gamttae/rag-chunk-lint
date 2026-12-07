"""Retrieval-quality evaluation for the chunker benchmark.

``bench`` normally measures the *shape* of the chunks a strategy produces. With a query set
(``--queries``) it also measures whether those chunks would actually be found: every strategy
is indexed with a small, dependency-free BM25 model and scored with Recall@k and MRR against
the answer strings each query names.

This is a lexical proxy. It rewards chunks that contain the words of the answer, which is a
useful lower bound but not the same thing as embedding-based semantic retrieval.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from .loaders import InputError

TOKEN_RE = re.compile(r"[0-9a-z]+|[\uac00-\ud7a3]+|[\u3040-\u30ff]+|[\u4e00-\u9fff]")
QUERY_FIELDS = ("query", "question", "q")
EXPECTED_FIELDS = ("expected", "answer_substrings", "expected_substrings")
KEYWORD_FIELDS = ("keywords",)

DEFAULT_TOP_K = 3
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> List[str]:
    """Lowercase lexical tokens: latin/number runs, Korean words, single CJK characters."""

    return TOKEN_RE.findall(text.casefold())


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass
class QueryItem:
    """One evaluation query: what to ask, and how to recognise the answering chunk."""

    query: str
    expected: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.expected, str):
            self.expected = [self.expected]
        if isinstance(self.keywords, str):
            self.keywords = [self.keywords]

    @property
    def label(self) -> str:
        return self.id or self.query

    def matches(self, text: str) -> bool:
        """A chunk answers this query when it contains an expected string (any) or every
        keyword (all), case-insensitively and with whitespace collapsed."""

        haystack = normalize_text(text)
        if any(normalize_text(item) in haystack for item in self.expected if item.strip()):
            return True
        if self.keywords and all(
            normalize_text(item) in haystack for item in self.keywords if item.strip()
        ):
            return True
        return False


@dataclass
class RetrievalScore:
    """Aggregate retrieval quality of one chunking strategy."""

    queries: int
    top_k: int
    hits: int
    recall_at_k: float
    mrr: float
    mean_hit_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "queries": self.queries,
            "top_k": self.top_k,
            "hits": self.hits,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "mean_hit_score": round(self.mean_hit_score, 4),
        }


class BM25:
    """Minimal BM25 ranking over a fixed corpus of texts."""

    def __init__(self, texts: Sequence[str], k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.term_frequencies = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.term_frequencies]
        self.count = len(texts)
        self.avg_length = (sum(self.lengths) / self.count) if self.count else 0.0
        document_frequency: Counter = Counter()
        for counts in self.term_frequencies:
            document_frequency.update(counts.keys())
        self.idf = {
            term: math.log(1.0 + (self.count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query: str) -> List[float]:
        terms = tokenize(query)
        if not terms or not self.count:
            return [0.0] * self.count
        weights = Counter(terms)
        results = []
        for index, counts in enumerate(self.term_frequencies):
            length = self.lengths[index]
            numerator_norm = self.k1 * (1.0 - self.b + self.b * length / self.avg_length)
            score = 0.0
            for term, weight in weights.items():
                frequency = counts.get(term)
                if not frequency:
                    continue
                idf = self.idf.get(term, 0.0)
                score += weight * idf * frequency * (self.k1 + 1.0) / (frequency + numerator_norm)
            results.append(score)
        return results

    def rank(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        scores = self.scores(query)
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        return [(index, scores[index]) for index in order[:top_k]]


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        items = []
        for entry in value:
            if not isinstance(entry, str):
                raise InputError("expected/answer_substrings/keywords entries must be strings")
            if entry.strip():
                items.append(entry)
        return items
    raise InputError("expected/answer_substrings/keywords must be a string or a list of strings")


def parse_query_record(record: Any, where: str) -> QueryItem:
    if not isinstance(record, dict):
        raise InputError(f"{where}: expected a JSON object")
    query = ""
    for key in QUERY_FIELDS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            query = value
            break
    if not query:
        raise InputError(f"{where}: no query text found (looked for {', '.join(QUERY_FIELDS)})")
    expected: List[str] = []
    for key in EXPECTED_FIELDS:
        expected.extend(_as_list(record.get(key)))
    keywords: List[str] = []
    for key in KEYWORD_FIELDS:
        keywords.extend(_as_list(record.get(key)))
    if not expected and not keywords:
        raise InputError(
            f"{where}: a query needs 'expected' (or 'answer_substrings') "
            "or 'keywords' so relevance can be judged"
        )
    identifier = record.get("id")
    return QueryItem(
        query=query,
        expected=expected,
        keywords=keywords,
        id=str(identifier) if identifier is not None else "",
    )


def load_queries(path: str) -> List[QueryItem]:
    """Load a `.jsonl` (one query per line) or `.json` (array or {"queries": [...]}) file."""

    if not os.path.exists(path):
        raise InputError(f"{path}: file not found")
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in (".jsonl", ".json"):
        raise InputError(f"{path}: queries must be .jsonl or .json")
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            raw = handle.read()
    except OSError as exc:
        raise InputError(f"{path}: cannot read file ({exc.strerror or exc})") from None

    if suffix == ".jsonl":
        records: List[Any] = []
        for line_no, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from None
    else:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InputError(f"{path}: invalid JSON ({exc.msg})") from None
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            value = payload.get("queries")
            if not isinstance(value, list):
                raise InputError(f"{path}: expected a JSON array or an object with 'queries'")
            records = value
        else:
            raise InputError(f"{path}: expected a JSON array or an object with 'queries'")
    if not records:
        raise InputError(f"{path}: no queries found")
    items = []
    for index, record in enumerate(records):
        items.append(parse_query_record(record, f"{path} query {index}"))
    return items


def evaluate_retrieval(
    chunks: Sequence[Any],
    queries: Sequence[QueryItem],
    top_k: int = DEFAULT_TOP_K,
) -> RetrievalScore:
    """Score one strategy's chunks with BM25 Recall@k and MRR."""

    if top_k < 1:
        raise ValueError("--top-k must be at least 1")
    texts = [chunk.text for chunk in chunks]
    index = BM25(texts)
    hits = 0
    reciprocal_sum = 0.0
    score_sum = 0.0
    for item in queries:
        ranking = index.rank(item.query, top_k)
        for rank, (chunk_index, score) in enumerate(ranking, start=1):
            if score <= 0:
                break
            if item.matches(texts[chunk_index]):
                hits += 1
                reciprocal_sum += 1.0 / rank
                score_sum += score
                break
    count = len(queries) or 1
    return RetrievalScore(
        queries=len(queries),
        top_k=top_k,
        hits=hits,
        recall_at_k=hits / count,
        mrr=reciprocal_sum / count,
        mean_hit_score=score_sum / count,
    )
