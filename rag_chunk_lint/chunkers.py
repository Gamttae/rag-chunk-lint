"""Built-in chunking strategies: fixed, sentence, markdown, recursive.

All strategies size chunks with the token *estimate* from :mod:`rag_chunk_lint.tokens`; the
README spells out the constants. Markdown keeps fenced code blocks, tables, lists and headings
intact even when that makes a chunk larger than the budget, because a code block cut in half is
worse than an oversized chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from .models import ChunkDraft
from .tokens import estimate_tokens, tokens_to_chars

STRATEGIES = ("fixed", "sentence", "markdown", "recursive")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")
_WORD = re.compile(r"\S+\s*")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_HEADING = re.compile(r"^(#{1,6})\s+")


def normalize_strategy(name: str) -> str:
    value = (name or "").strip().lower()
    if value not in STRATEGIES:
        raise ValueError(
            "unknown chunking strategy {!r}; choose one of {}".format(name, ", ".join(STRATEGIES))
        )
    return value


def chunk_text(
    text: str,
    strategy: str = "recursive",
    chunk_size: int = 300,
    overlap: int = 0,
    inject_headings: bool = False,
) -> List[ChunkDraft]:
    """Split ``text`` into drafts using ``strategy`` (sizes in estimated tokens)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    strategy = normalize_strategy(strategy)
    if not text.strip():
        return []

    if strategy == "fixed":
        return _chunk_fixed(text, chunk_size, overlap)
    if strategy == "sentence":
        return _chunk_sentence(text, chunk_size, overlap)
    if strategy == "markdown":
        return _chunk_markdown(text, chunk_size, overlap, inject_headings)
    return _chunk_recursive(text, chunk_size, overlap)


def _chunk_fixed(text: str, chunk_size: int, overlap: int) -> List[ChunkDraft]:
    size_chars = max(1, tokens_to_chars(chunk_size, text))
    overlap_chars = tokens_to_chars(overlap, text) if overlap else 0
    step = max(1, size_chars - overlap_chars)
    drafts = []
    for start in range(0, len(text), step):
        piece = text[start : start + size_chars]
        if piece.strip():
            drafts.append(ChunkDraft(piece.strip()))
        if start + size_chars >= len(text):
            break
    return drafts


def _sentence_units(text: str) -> List[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text)]
    units = [part + " " for part in parts if part]
    if units:
        units[-1] = units[-1].rstrip()
    return units


def _chunk_sentence(text: str, chunk_size: int, overlap: int) -> List[ChunkDraft]:
    return [ChunkDraft(chunk) for chunk in pack_units(_sentence_units(text), chunk_size, overlap)]


def pack_units(
    units: Sequence[str], chunk_size: int, overlap: int = 0, separator: str = ""
) -> List[str]:
    """Greedily pack units into token budgets, joining them with ``separator``."""
    units = [unit for unit in units if unit.strip()]
    if not units:
        return []
    costs = [estimate_tokens(unit) for unit in units]
    chunks: List[str] = []
    start = 0
    count = len(units)
    while start < count:
        end = start
        total = 0
        while end < count:
            cost = costs[end]
            if end > start and total + cost > chunk_size:
                break
            total += cost
            end += 1
            if total >= chunk_size:
                break
        chunk = separator.join(units[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= count:
            break
        new_start = end
        carried = 0
        while new_start - 1 > start and carried + costs[new_start - 1] <= overlap:
            new_start -= 1
            carried += costs[new_start]
        start = new_start if new_start > start else end
    return chunks


def _recursive_units(text: str, chunk_size: int) -> List[str]:
    """Paragraphs, then sentences, then words, then hard character splits."""
    units: List[str] = []
    paragraphs = re.split(r"(\n\s*\n)", text)
    pending = ""
    for part in paragraphs:
        if not part:
            continue
        if part.isspace():
            pending += part
            continue
        paragraph = pending + part
        pending = ""
        if estimate_tokens(paragraph) <= chunk_size:
            units.append(paragraph)
            continue
        for sentence in _sentence_units(paragraph):
            if estimate_tokens(sentence) <= chunk_size:
                units.append(sentence)
                continue
            for word in _WORD.findall(sentence):
                if estimate_tokens(word) <= chunk_size:
                    units.append(word)
                else:
                    units.extend(_hard_split(word, chunk_size))
    if pending:
        units.append(pending)
    return units


def _hard_split(text: str, chunk_size: int) -> List[str]:
    size_chars = max(1, tokens_to_chars(chunk_size, text))
    return [text[start : start + size_chars] for start in range(0, len(text), size_chars)]


def _chunk_recursive(text: str, chunk_size: int, overlap: int) -> List[ChunkDraft]:
    units = _recursive_units(text, chunk_size)
    return [ChunkDraft(chunk) for chunk in pack_units(units, chunk_size, overlap)]


@dataclass
class _Block:
    text: str
    kind: str  # heading | code | table | list | paragraph
    level: int = 0


@dataclass
class _Section:
    headings: Tuple[str, ...]
    blocks: List[_Block]


def parse_markdown(text: str) -> List[Tuple[Tuple[str, ...], List[str]]]:
    """Split markdown into (heading path, blocks) sections.

    Headings are kept as their own block so an empty section is visible to the linter.
    """
    blocks = _markdown_blocks(text)
    sections: List[_Section] = []
    stack: List[Tuple[int, str]] = []
    current: Optional[_Section] = None
    for block in blocks:
        if block.kind == "heading":
            stack = [item for item in stack if item[0] < block.level]
            stack.append((block.level, block.text.lstrip("#").strip()))
            path = tuple(title for _, title in stack)
            current = _Section(headings=path, blocks=[])
            sections.append(current)
            current.blocks.append(block)
        else:
            if current is None:
                current = _Section(headings=(), blocks=[])
                sections.append(current)
            current.blocks.append(block)
    return [(section.headings, [block.text for block in section.blocks]) for section in sections]


def _markdown_blocks(text: str) -> List[_Block]:
    lines = text.split("\n")
    blocks: List[_Block] = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            buffer = [line]
            index += 1
            while index < total:
                buffer.append(lines[index])
                if lines[index].strip().startswith(fence):
                    index += 1
                    break
                index += 1
            blocks.append(_Block("\n".join(buffer), "code"))
            continue

        heading = _HEADING.match(stripped)
        if heading and not line.startswith("    "):
            blocks.append(_Block(stripped, "heading", len(heading.group(1))))
            index += 1
            continue

        if stripped.startswith("|") and stripped.count("|") >= 2:
            buffer = []
            while index < total and lines[index].strip().startswith("|"):
                buffer.append(lines[index].rstrip())
                index += 1
            blocks.append(_Block("\n".join(buffer), "table"))
            continue

        if _LIST_ITEM.match(line):
            buffer = []
            while index < total and lines[index].strip() and _LIST_ITEM.match(lines[index]):
                buffer.append(lines[index].rstrip())
                index += 1
            blocks.append(_Block("\n".join(buffer), "list"))
            continue

        buffer = [line.rstrip()]
        index += 1
        while index < total:
            nxt = lines[index]
            if not nxt.strip():
                break
            if nxt.lstrip().startswith(("```", "~~~")):
                break
            if _HEADING.match(nxt.strip()):
                break
            if nxt.strip().startswith("|"):
                break
            buffer.append(nxt.rstrip())
            index += 1
        blocks.append(_Block("\n".join(buffer), "paragraph"))
    return blocks


def _chunk_markdown(
    text: str, chunk_size: int, overlap: int, inject_headings: bool
) -> List[ChunkDraft]:
    drafts: List[ChunkDraft] = []
    for headings, blocks in parse_markdown(text):
        units = blocks
        chunks = pack_units(units, chunk_size, overlap, separator="\n\n")
        for position, chunk in enumerate(chunks):
            body = chunk
            if inject_headings and headings and position > 0:
                body = " > ".join(headings) + "\n\n" + chunk
            drafts.append(ChunkDraft(body, headings))
    return drafts


def chunk_documents(
    documents: Iterable[Tuple[str, str]],
    strategy: str,
    chunk_size: int,
    overlap: int,
    inject_headings: bool = False,
) -> List[ChunkDraft]:
    """Chunk several (source name, text) documents, concatenating the drafts."""
    drafts: List[ChunkDraft] = []
    for _, text in documents:
        drafts.extend(
            chunk_text(
                text,
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
                inject_headings=inject_headings,
            )
        )
    return drafts
