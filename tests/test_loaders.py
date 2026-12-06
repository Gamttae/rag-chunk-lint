from __future__ import annotations

import json

import pytest

from rag_chunk_lint.loaders import (
    InputError,
    chunks_from_documents,
    detect_kind,
    document_strategy,
    load_chunk_file,
    load_documents,
    load_input,
)


def write(path, text: str):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_jsonl_text_id_and_metadata(tmp_path):
    path = write(
        tmp_path / "chunks.jsonl",
        json.dumps({"id": "a1", "text": "Hello world", "metadata": {"page": 3}}) + "\n",
    )
    chunks = load_chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0].id == "a1"
    assert chunks[0].text == "Hello world"
    assert chunks[0].metadata == {"page": 3}
    assert chunks[0].source == "chunks.jsonl"
    assert chunks[0].index == 0


@pytest.mark.parametrize("field", ["content", "page_content", "body", "document", "chunk"])
def test_text_field_aliases(tmp_path, field):
    record = {"id": "x", field: "Alias text"}
    path = write(tmp_path / "c.jsonl", json.dumps(record) + "\n")
    assert load_chunk_file(path)[0].text == "Alias text"


def test_id_falls_back_to_source_and_index(tmp_path):
    path = write(tmp_path / "c.jsonl", json.dumps({"text": "no id here"}) + "\n")
    assert load_chunk_file(path)[0].id == "c.jsonl#0"


def test_extra_fields_become_metadata(tmp_path):
    record = {"text": "Body", "section": "intro", "lang": "en"}
    path = write(tmp_path / "c.jsonl", json.dumps(record) + "\n")
    metadata = load_chunk_file(path)[0].metadata
    assert metadata == {"section": "intro", "lang": "en"}


def test_json_array_of_records(tmp_path):
    payload = [{"text": "one"}, {"text": "two"}]
    path = write(tmp_path / "c.json", json.dumps(payload))
    chunks = load_chunk_file(path)
    assert [chunk.text for chunk in chunks] == ["one", "two"]
    assert [chunk.id for chunk in chunks] == ["c.json#0", "c.json#1"]


def test_json_object_with_chunks_key(tmp_path):
    payload = {"chunks": [{"text": "one"}, {"text": "two"}, {"text": "three"}]}
    path = write(tmp_path / "c.json", json.dumps(payload))
    assert len(load_chunk_file(path)) == 3


def test_json_single_record_object(tmp_path):
    path = write(tmp_path / "c.json", json.dumps({"id": "only", "text": "single"}))
    chunks = load_chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0].id == "only"


def test_json_list_of_strings(tmp_path):
    path = write(tmp_path / "c.json", json.dumps(["alpha", "beta"]))
    chunks = load_chunk_file(path)
    assert [chunk.text for chunk in chunks] == ["alpha", "beta"]


def test_invalid_jsonl_reports_the_line(tmp_path):
    path = write(tmp_path / "c.jsonl", '{"text": "ok"}\nnot json\n')
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(path)
    assert ":2:" in str(excinfo.value)
    assert "invalid JSON" in str(excinfo.value)


def test_missing_text_field_is_an_error(tmp_path):
    path = write(tmp_path / "c.jsonl", json.dumps({"id": "a", "value": "x"}) + "\n")
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(path)
    assert "no text field" in str(excinfo.value)


def test_non_object_record_is_an_error(tmp_path):
    path = write(tmp_path / "c.json", json.dumps([3]))
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(path)
    assert "JSON object" in str(excinfo.value)


def test_missing_file(tmp_path):
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(str(tmp_path / "nope.jsonl"))
    assert "not found" in str(excinfo.value)


def test_empty_jsonl_has_no_chunks(tmp_path):
    path = write(tmp_path / "empty.jsonl", "\n\n")
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(path)
    assert "no chunks" in str(excinfo.value)


def test_unsupported_suffix(tmp_path):
    path = write(tmp_path / "data.csv", "a,b\n")
    with pytest.raises(InputError) as excinfo:
        detect_kind(path)
    assert "unsupported input" in str(excinfo.value)


def test_load_documents_single_file(tmp_path):
    path = write(tmp_path / "doc.md", "# Title\n\nBody.")
    documents = load_documents(path)
    assert documents == [("doc.md", "# Title\n\nBody.")]


def test_load_documents_directory_is_recursive(tmp_path):
    write(tmp_path / "a.md", "alpha")
    (tmp_path / "nested").mkdir()
    write(tmp_path / "nested" / "b.txt", "beta")
    documents = load_documents(str(tmp_path))
    assert [name for name, _ in documents] == ["a.md", "nested/b.txt"]


def test_load_documents_glob_filter(tmp_path):
    write(tmp_path / "a.md", "alpha")
    write(tmp_path / "b.txt", "beta")
    documents = load_documents(str(tmp_path), globs=("*.md",))
    assert [name for name, _ in documents] == ["a.md"]


def test_load_documents_no_match(tmp_path):
    write(tmp_path / "a.csv", "x")
    with pytest.raises(InputError) as excinfo:
        load_documents(str(tmp_path))
    assert "no documents matched" in str(excinfo.value)


def test_invalid_bytes_are_replaced_not_fatal(tmp_path):
    path = tmp_path / "bad.md"
    path.write_bytes(b"hello \xff world")
    documents = load_documents(str(path))
    assert "\ufffd" in documents[0][1]


def test_document_strategy_auto():
    assert document_strategy("guide.md", "auto") == "markdown"
    assert document_strategy("notes.txt", "auto") == "recursive"
    assert document_strategy("notes.txt", "sentence") == "sentence"


def test_chunks_from_documents_assigns_ids_and_metadata():
    chunks = chunks_from_documents([("guide.md", "# Title\n\nBody text.")], strategy="auto")
    assert chunks[0].source == "guide.md"
    assert chunks[0].id == "guide.md#0"
    assert chunks[0].metadata["strategy"] == "markdown"
    assert chunks[0].headings == ("Title",)


def test_load_input_chunk_kind(tmp_path):
    path = write(tmp_path / "c.jsonl", json.dumps({"text": "hello"}) + "\n")
    chunks, kind = load_input(path)
    assert kind == "chunks"
    assert chunks[0].text == "hello"


def test_load_input_document_kind(tmp_path):
    path = write(tmp_path / "d.txt", "One sentence. Two sentence.")
    chunks, kind = load_input(path, strategy="sentence", chunk_size=5)
    assert kind == "documents"
    assert len(chunks) >= 2


def test_json_object_with_unknown_shape(tmp_path):
    path = write(tmp_path / "c.json", json.dumps({"weird": 1}))
    with pytest.raises(InputError) as excinfo:
        load_chunk_file(path)
    assert "expected a JSON array" in str(excinfo.value)
