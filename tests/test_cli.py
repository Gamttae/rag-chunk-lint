from __future__ import annotations

import json
import os

import pytest

from rag_chunk_lint import __version__
from rag_chunk_lint.cli import main

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
BAD = os.path.join(EXAMPLES, "chunks-bad.jsonl")
HANDBOOK = os.path.join(EXAMPLES, "handbook.md")


@pytest.fixture()
def secret_file(tmp_path):
    path = tmp_path / "secret.jsonl"
    path.write_text(
        json.dumps({"text": "Deploy key AKIAIOSFODNN7EXAMPLE and password=Sup3rSecretValue99."})
        + "\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture()
def clean_file(tmp_path):
    path = tmp_path / "clean.md"
    path.write_text(
        "# Guide\n\nA first complete sentence. A second complete sentence.\n",
        encoding="utf-8",
    )
    return str(path)


def test_bare_path_runs_lint(capsys):
    assert main([BAD]) == 0
    out = capsys.readouterr().out
    assert "Issues" in out
    assert "RCL001" in out


def test_explicit_lint_command(capsys):
    assert main(["lint", BAD]) == 0
    assert "Token length" in capsys.readouterr().out


def test_json_output(capsys):
    assert main([BAD, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "rag-chunk-lint"
    assert payload["version"] == __version__
    assert payload["input"] == "chunks"
    assert payload["summary"]["chunks"] == 13
    assert payload["summary"]["issues"]["errors"] >= 4
    assert "RCL001" in payload["summary"]["issues"]["by_code"]
    assert payload["issues"][0]["location"]


def test_check_gate_fails_on_bad_chunks(capsys):
    assert main([BAD, "--check"]) == 2
    out = capsys.readouterr().out
    assert "Result: FAIL" in out


def test_check_gate_passes_on_clean_document(clean_file, capsys):
    assert main([clean_file, "--check"]) == 0
    assert "Result: PASS" in capsys.readouterr().out


def test_check_gate_with_json_still_exits_two(capsys):
    assert main([BAD, "--json", "--check"]) == 2
    json.loads(capsys.readouterr().out)


def test_limit_truncates_issue_list(capsys):
    assert main([BAD, "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "more issue(s)" in out


def test_limit_zero_prints_all(capsys):
    assert main([BAD, "--limit", "0"]) == 0
    assert "more issue(s)" not in capsys.readouterr().out


def test_disable_rule(capsys):
    assert main([BAD, "--disable", "RCL004"]) == 0
    out = capsys.readouterr().out
    assert "RCL004" not in out
    assert "RCL001" in out


def test_disable_multiple_rules(capsys):
    assert main([BAD, "--disable", "RCL004,RCL003"]) == 0
    out = capsys.readouterr().out
    assert "RCL003" not in out


def test_secrets_are_opt_in(secret_file, capsys):
    assert main([secret_file]) == 0
    assert "RCL008" not in capsys.readouterr().out

    assert main([secret_file, "--secrets"]) == 0
    out = capsys.readouterr().out
    assert "RCL008" in out
    assert "AKIA" not in out


def test_missing_input_returns_three(tmp_path, capsys):
    assert main([str(tmp_path / "nope.jsonl")]) == 3
    assert "error" in capsys.readouterr().err


def test_unsupported_input_returns_three(tmp_path, capsys):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n")
    assert main([str(path)]) == 3
    assert "unsupported input" in capsys.readouterr().err


def test_invalid_rule_code_returns_three(capsys):
    assert main([BAD, "--disable", "RCL999"]) == 3
    assert "unknown rule code" in capsys.readouterr().err


def test_zero_chunk_size_returns_three(capsys):
    assert main([HANDBOOK, "--chunk-size", "0"]) == 3
    assert "positive" in capsys.readouterr().err


def test_overlap_must_be_smaller_than_chunk_size(capsys):
    assert main([HANDBOOK, "--chunk-size", "100", "--overlap", "100"]) == 3
    assert "smaller" in capsys.readouterr().err


def test_directory_input(tmp_path, capsys):
    (tmp_path / "a.md").write_text("# A\n\nFirst sentence. Second sentence.\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("Plain text sentence. Another one.\n", encoding="utf-8")
    assert main([str(tmp_path), "--strategy", "sentence", "--chunk-size", "50"]) == 0
    out = capsys.readouterr().out
    assert "2 source(s)" in out


def test_txt_document_recursive_strategy(tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text("One paragraph here.\n\nAnother paragraph here.\n", encoding="utf-8")
    assert main([str(path), "--strategy", "recursive", "--chunk-size", "10"]) == 0
    assert "chunked with recursive" in capsys.readouterr().out


def test_bench_text(capsys):
    assert main(["bench", HANDBOOK, "--strategies", "fixed,markdown"]) == 0
    out = capsys.readouterr().out
    assert "Strategy comparison" in out
    assert "fixed" in out
    assert "markdown" in out


def test_bench_json(capsys):
    assert main(["bench", HANDBOOK, "--json", "--strategies", "fixed,sentence"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "rag-chunk-lint"
    assert [entry["strategy"] for entry in payload["strategies"]] == ["fixed", "sentence"]
    assert payload["max_tokens"] == 300


def test_bench_rejects_prechunked_input(capsys):
    assert main(["bench", BAD]) == 3
    assert "raw documents" in capsys.readouterr().err


def test_bench_with_inject_headings(capsys):
    assert main(["bench", HANDBOOK, "--strategies", "markdown", "--inject-headings"]) == 0
    assert "heading path prepended" in capsys.readouterr().out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_help_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "rag-chunk-lint" in capsys.readouterr().out


def test_no_arguments_prints_help_and_returns_three(capsys):
    assert main([]) == 3
    assert "usage" in capsys.readouterr().err.lower()
