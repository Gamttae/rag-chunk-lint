"""Input loading: already-chunked JSON/JSONL, or raw Markdown/text files."""

from __future__ import annotations

import glob as globlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .chunkers import chunk_text
from .models import Chunk

CHUNK_SUFFIXES = (".jsonl", ".json")
DOCUMENT_SUFFIXES = (".md", ".markdown", ".txt", ".text")
TEXT_FIELDS = ("text", "content", "page_content", "chunk", "body", "document")
ID_FIELDS = ("id", "chunk_id", "doc_id", "key")
META_FIELDS = ("metadata", "meta")
DEFAULT_GLOBS = ("*.md", "*.markdown", "*.txt")


class InputError(Exception):
    """The input path is missing, unreadable, or not in a supported shape."""


def detect_kind(path: str) -> str:
    """Return ``"chunks"`` or ``"documents"`` for a path."""
    if os.path.isdir(path):
        return "documents"
    suffix = os.path.splitext(path)[1].lower()
    if suffix in CHUNK_SUFFIXES:
        return "chunks"
    if suffix in DOCUMENT_SUFFIXES:
        return "documents"
    raise InputError(
        f"unsupported input {path!r}: expected .jsonl/.json chunks or .md/.txt documents"
    )


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError as exc:
        raise InputError(f"{path}: cannot read file ({exc.strerror or exc})") from None


def _pick_text(record: Dict[str, Any]) -> Optional[str]:
    for field in TEXT_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            return value
    return None


def _record_to_chunk(record: Any, source: str, index: int, where: str) -> Chunk:
    if isinstance(record, str):
        return Chunk(text=record, id=f"{source}#{index}", source=source, index=index)
    if not isinstance(record, dict):
        raise InputError(f"{where}: expected a JSON object or string, got {type(record).__name__}")
    text = _pick_text(record)
    if text is None:
        raise InputError(
            "{}: no text field found (looked for {})".format(where, ", ".join(TEXT_FIELDS))
        )
    identifier = None
    for field in ID_FIELDS:
        value = record.get(field)
        if isinstance(value, (str, int)) and str(value):
            identifier = str(value)
            break
    metadata: Dict[str, Any] = {}
    for field in META_FIELDS:
        value = record.get(field)
        if isinstance(value, dict):
            metadata.update(value)
    if not metadata:
        skip = set(TEXT_FIELDS) | set(ID_FIELDS) | set(META_FIELDS)
        metadata = {key: value for key, value in record.items() if key not in skip}
    return Chunk(
        text=text,
        id=identifier or f"{source}#{index}",
        source=source,
        index=index,
        metadata=metadata,
    )


def load_chunk_file(path: str) -> List[Chunk]:
    """Load a ``.jsonl`` or ``.json`` file of pre-chunked records."""
    if not os.path.exists(path):
        raise InputError(f"{path}: file not found")
    raw = _read_text(path)
    source = os.path.basename(path)
    records: List[Any] = []
    if path.lower().endswith(".jsonl"):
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
        records = _records_from_json(payload, path)
    if not records:
        raise InputError(f"{path}: no chunks found")
    chunks = []
    for index, record in enumerate(records):
        chunks.append(_record_to_chunk(record, source, index, f"{path} record {index}"))
    return chunks


def _records_from_json(payload: Any, path: str) -> List[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for field in ("chunks", "documents", "data", "records"):
            value = payload.get(field)
            if isinstance(value, list):
                return value
        if _pick_text(payload) is not None or isinstance(payload, str):
            return [payload]
    raise InputError(
        f"{path}: expected a JSON array of chunks, an object with a 'chunks' array, or one record"
    )


def load_documents(path: str, globs: Sequence[str] = DEFAULT_GLOBS) -> List[Tuple[str, str]]:
    """Load raw ``.md``/``.txt`` files as (relative source name, text) pairs."""
    if not os.path.exists(path):
        raise InputError(f"{path}: path not found")
    if os.path.isfile(path):
        return [(os.path.basename(path), _read_text(path))]

    patterns = []
    for pattern in globs:
        patterns.append(os.path.join(path, "**", pattern))
    found = set()
    for pattern in patterns:
        for match in globlib.glob(pattern, recursive=True):
            if os.path.isfile(match):
                found.add(match)
    if not found:
        raise InputError(
            "{}: no documents matched {} (pass --glob to change the pattern)".format(
                path, ", ".join(globs)
            )
        )
    documents = []
    for file_path in sorted(found):
        relative = os.path.relpath(file_path, path)
        documents.append((relative.replace(os.sep, "/"), _read_text(file_path)))
    return documents


def document_strategy(source: str, requested: str) -> str:
    """Resolve ``auto`` per document: Markdown files get markdown, everything else recursive."""
    if requested != "auto":
        return requested
    lowered = source.lower()
    if lowered.endswith((".md", ".markdown")):
        return "markdown"
    return "recursive"


def chunks_from_documents(
    documents: Iterable[Tuple[str, str]],
    strategy: str = "auto",
    chunk_size: int = 300,
    overlap: int = 0,
    inject_headings: bool = False,
) -> List[Chunk]:
    """Chunk raw documents into :class:`Chunk` objects with stable ids."""
    chunks: List[Chunk] = []
    for source, text in documents:
        chosen = document_strategy(source, strategy)
        drafts = chunk_text(
            text,
            strategy=chosen,
            chunk_size=chunk_size,
            overlap=overlap,
            inject_headings=inject_headings,
        )
        for index, draft in enumerate(drafts):
            chunks.append(
                Chunk(
                    text=draft.text,
                    id=f"{source}#{index}",
                    source=source,
                    index=index,
                    headings=draft.headings,
                    metadata={"strategy": chosen},
                )
            )
    return chunks


def load_input(
    path: str,
    strategy: str = "auto",
    chunk_size: int = 300,
    overlap: int = 0,
    globs: Sequence[str] = DEFAULT_GLOBS,
    inject_headings: bool = False,
) -> Tuple[List[Chunk], str]:
    """Load either pre-chunked records or raw documents. Returns (chunks, kind)."""
    kind = detect_kind(path)
    if kind == "chunks":
        return load_chunk_file(path), kind
    documents = load_documents(path, globs)
    return (
        chunks_from_documents(
            documents,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap,
            inject_headings=inject_headings,
        ),
        kind,
    )
