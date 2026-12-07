from __future__ import annotations

import json
import os

import pytest

from rag_chunk_lint.bench import run_bench
from rag_chunk_lint.cli import main
from rag_chunk_lint.eval import (
    BM25,
    QueryItem,
    evaluate_retrieval,
    load_queries,
    tokenize,
)
from rag_chunk_lint.loaders import InputError
from rag_chunk_lint.models import Chunk

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
HANDBOOK = os.path.join(EXAMPLES, "handbook.md")
QUERIES = os.path.join(EXAMPLES, "queries.jsonl")


def chunk(text: str, index: int = 0) -> Chunk:
    return Chunk(text=text, id=f"d#{index}", source="d", index=index)


def write_queries(tmp_path, records, name="q.jsonl"):
    path = tmp_path / name
    if name.endswith(".jsonl"):
        body = "\n".join(json.dumps(record) for record in records) + "\n"
    else:
        body = json.dumps(records)
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_tokenize_keeps_korean_words_and_splits_cjk():
    assert tokenize("Hello, World 42!") == ["hello", "world", "42"]
    assert tokenize("청킹 전략") == ["청킹", "전략"]
    assert tokenize("検索") == ["検", "索"]


def test_bm25_ranks_matching_document_first():
    index = BM25(
        [
            "Chunk sizing depends on the content type.",
            "Overlap inflates the index and creates near-duplicates.",
            "Code fences should stay atomic.",
        ]
    )
    ranking = index.rank("overlap index", 2)
    assert ranking[0][0] == 1
    assert ranking[0][1] > ranking[1][1]


def test_bm25_empty_corpus_is_safe():
    assert BM25([]).rank("anything", 3) == []


def test_bm25_unknown_terms_score_zero():
    index = BM25(["alpha beta", "gamma delta"])
    assert index.rank("zebra", 2)[0][1] == 0.0


def test_query_matches_expected_substrings_case_insensitively():
    item = QueryItem(query="q", expected=["Drop TABLE"])
    assert item.matches("please   drop table users") is True
    assert item.matches("keep the table") is False


def test_query_requires_every_keyword():
    item = QueryItem(query="q", keywords=["RCL002", "header"])
    assert item.matches("RCL002 catches table rows without a header") is True
    assert item.matches("RCL002 catches odd fences") is False


def test_query_accepts_any_of_several_expected_strings():
    item = QueryItem(query="q", expected=["first", "second"])
    assert item.matches("the second option") is True


def test_evaluate_retrieval_scores_a_perfect_hit():
    chunks = [chunk("unrelated text"), chunk("the answer is forty two")]
    queries = [QueryItem(query="answer", expected="forty two")]
    score = evaluate_retrieval(chunks, queries, top_k=2)
    assert score.queries == 1
    assert score.hits == 1
    assert score.recall_at_k == 1.0
    assert score.mrr == 1.0
    assert score.mean_hit_score > 0


def test_evaluate_retrieval_counts_a_miss():
    chunks = [chunk("unrelated text")]
    queries = [QueryItem(query="answer", expected="forty two")]
    score = evaluate_retrieval(chunks, queries, top_k=3)
    assert score.hits == 0
    assert score.recall_at_k == 0.0
    assert score.mrr == 0.0


def test_evaluate_retrieval_respects_top_k():
    chunks = [
        chunk("oranges oranges oranges oranges"),
        chunk("oranges"),
        chunk("oranges apples"),
    ]
    query = QueryItem(query="oranges", expected="apples")
    assert evaluate_retrieval(chunks, [query], top_k=2).hits == 0
    assert evaluate_retrieval(chunks, [query], top_k=3).hits == 1


def test_bm25_rank_limits_results():
    index = BM25(["alpha", "alpha", "alpha"])
    assert len(index.rank("alpha", 2)) == 2


def test_evaluate_retrieval_rejects_zero_top_k():
    with pytest.raises(ValueError):
        evaluate_retrieval([chunk("a")], [QueryItem(query="a", expected="a")], top_k=0)


def test_load_queries_jsonl():
    items = load_queries(QUERIES)
    assert len(items) >= 5
    assert all(item.query for item in items)
    assert all(item.expected or item.keywords for item in items)


def test_load_queries_json_array(tmp_path):
    path = write_queries(
        tmp_path,
        [{"query": "What is BM25?", "answer_substrings": ["lexical"]}],
        name="q.json",
    )
    items = load_queries(path)
    assert items[0].expected == ["lexical"]


def test_load_queries_json_object(tmp_path):
    path = write_queries(
        tmp_path, [{"question": "Why?", "keywords": "because"}], name="q.json"
    )
    items = load_queries(path)
    assert items[0].query == "Why?"
    assert items[0].keywords == ["because"]


def test_load_queries_requires_query_text(tmp_path):
    path = write_queries(tmp_path, [{"expected": "x"}])
    with pytest.raises(InputError, match="no query text"):
        load_queries(path)


def test_load_queries_requires_expected_or_keywords(tmp_path):
    path = write_queries(tmp_path, [{"query": "?"}])
    with pytest.raises(InputError, match="needs 'expected'"):
        load_queries(path)


def test_load_queries_rejects_bad_json(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(InputError, match="invalid JSON"):
        load_queries(str(path))


def test_load_queries_rejects_unsupported_suffix(tmp_path):
    path = tmp_path / "q.txt"
    path.write_text("query\n", encoding="utf-8")
    with pytest.raises(InputError, match="must be .jsonl or .json"):
        load_queries(str(path))


def test_load_queries_rejects_empty_file(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(InputError, match="no queries found"):
        load_queries(str(path))


def test_load_queries_rejects_non_string_expected(tmp_path):
    path = write_queries(tmp_path, [{"query": "q", "expected": [3]}])
    with pytest.raises(InputError, match="must be strings"):
        load_queries(path)


def test_run_bench_attaches_retrieval_scores():
    text = "The answer is forty two. Another paragraph about chunks."
    rows = run_bench(
        [("d.md", text)],
        ["markdown", "sentence"],
        chunk_size=50,
        queries=[QueryItem(query="answer", expected="forty two")],
        top_k=2,
    )
    assert all(row.retrieval is not None for row in rows)
    assert all(0.0 <= row.retrieval.recall_at_k <= 1.0 for row in rows)


def test_run_bench_without_queries_has_no_retrieval():
    rows = run_bench([("d.md", "text")], ["markdown"], chunk_size=50)
    assert rows[0].retrieval is None


def test_bench_cli_with_queries_text(capsys):
    assert main(["bench", HANDBOOK, "--strategies", "markdown,fixed", "--queries", QUERIES]) == 0
    out = capsys.readouterr().out
    assert "Retrieval" in out
    assert "recall@3" in out
    assert "MRR" in out


def test_bench_cli_with_queries_json(capsys):
    assert (
        main(
            [
                "bench",
                HANDBOOK,
                "--strategies",
                "markdown",
                "--queries",
                QUERIES,
                "--top-k",
                "5",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["queries"]["count"] == 7
    assert payload["queries"]["top_k"] == 5
    assert payload["queries"]["retriever"] == "bm25"
    assert payload["strategies"][0]["retrieval"]["recall_at_k"] is not None


def test_bench_cli_markdown(capsys):
    assert main(["bench", HANDBOOK, "--strategies", "markdown", "--markdown"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("**Chunking strategies**")
    assert "| strategy |" in out


def test_bench_cli_json_without_queries_has_null_retrieval(capsys):
    assert main(["bench", HANDBOOK, "--strategies", "markdown", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["queries"] is None
    assert payload["strategies"][0]["retrieval"] is None


def test_bench_cli_zero_top_k_returns_three(capsys):
    args = ["bench", HANDBOOK, "--queries", QUERIES, "--top-k", "0"]
    assert main(args) == 3
    assert "at least 1" in capsys.readouterr().err


def test_bench_cli_rejects_json_and_markdown_together(capsys):
    args = ["bench", HANDBOOK, "--json", "--markdown"]
    assert main(args) == 3
    assert "only one" in capsys.readouterr().err


def test_bench_cli_missing_query_file_returns_three(tmp_path, capsys):
    args = ["bench", HANDBOOK, "--queries", str(tmp_path / "nope.jsonl")]
    assert main(args) == 3
    assert "not found" in capsys.readouterr().err
