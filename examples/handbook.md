# Retrieval Handbook

A short, opinionated guide to preparing documents for retrieval-augmented generation. It is
written to be chunked: every section can stand alone, tables and code blocks are atomic, and
the headings tell you what a chunk is about even when the body is quoted out of context.

## Why chunk quality matters

Embedding a document is cheap. Re-embedding a corpus because the chunks were wrong is not.
Most retrieval failures are not embedding-model failures: they are chunks that lost their
heading, tables that arrived without a header row, code blocks cut in half, or five
near-identical chunks competing for the same top-k slot.

A chunk is the smallest unit your system can retrieve, rerank and cite. If a chunk cannot be
understood on its own, no amount of model quality will fix the answer that cites it. Treat
chunking as a data-quality step with its own tests, the same way you treat schema validation
before fine-tuning.

## Chunk sizing

There is no universal size. A support article, a legal contract and a Python library need
different budgets. What matters is that the size is explicit, measured in the tokenizer you
will actually embed with, and checked before indexing.

| Content type | Target tokens | Overlap | Notes |
| --- | --- | --- | --- |
| FAQ / short answers | 100 - 200 | 0 | one question per chunk |
| Product docs | 300 - 500 | 40 - 80 | keep tables whole |
| Source code | 200 - 400 | 0 | never split a function |
| Legal / policy | 400 - 700 | 60 - 100 | cite section numbers |
| Transcripts | 250 - 400 | 50 | split on speaker turns |

Overlap is insurance against a sentence landing on a boundary. It is not free: overlap
inflates the index, costs embedding tokens, and creates near-duplicate results that crowd out
diverse passages. Start at zero, add overlap only where retrieval evaluation shows a boundary
problem, and keep it well below a quarter of the chunk size.

## Keep code blocks atomic

A fenced code block that is cut in half is worse than an oversized chunk. The first half is
unparseable, the second half has no opening fence, and Markdown renderers will swallow the
rest of the document into a code block.

```python
def chunk_markdown(text, size):
    blocks = parse_blocks(text)
    chunks, current = [], []
    for block in blocks:
        if tokens(current + [block]) > size and current:
            chunks.append(join(current))
            current = []
        current.append(block)
    if current:
        chunks.append(join(current))
    return chunks
```

The rule is simple: fenced blocks and tables are atomic units. If one of them exceeds the
budget, return it as an oversized chunk and let the linter complain. A warning you can see is
better than silent corruption.

## Tables need their header

Markdown tables are only tables because of the separator row under the header. A chunk that
starts with body rows renders as a wall of pipes, and a model reading it has to guess which
column is which.

| Rule | Severity | What it catches |
| --- | --- | --- |
| RCL001 | error | odd number of code fences |
| RCL002 | warning | table rows without a header |
| RCL003 | warning | sentence cut at a chunk edge |
| RCL004 | error | chunk over the token budget |

When a table must be split, repeat the header and separator in every piece. That costs a few
tokens and saves the reader.

## Lists and headings

Lists survive chunking better than prose, but a list item split from its introducing sentence
loses meaning. Prefer keeping a short list with its lead-in. Headings are different: a chunk
that contains only a heading retrieves as a title with no content, and a chunk that ends with
a heading has already given away the next chunk's subject.

- Keep a heading with at least one paragraph of its body.
- Repeat the heading path in metadata when sections are long.
- Never emit a heading-only chunk unless the section is genuinely empty.

## Duplicates and boilerplate

Retrieval systems reward similarity, so duplicated text wins twice. Navigation bars, license
headers, repeated disclaimers and overlapping windows all produce chunks that look unique in
the source but identical after embedding. Measure the duplicate share before indexing; a
corpus with twenty percent redundant chunks has an effective index five times smaller than its
file count suggests.

## Measure before you embed

Build a small evaluation set of questions with known answers and the chunk that should be
retrieved. Compare chunking strategies against it. A strategy that looks worse by average
chunk length may win on answer recall because it keeps tables intact.

1. Pick twenty real questions.
2. Mark the passage that answers each one.
3. Chunk with two or three strategies.
4. Measure recall at ten, not precision at one.
5. Only then spend money on embeddings.

## Checklist

- Chunk sizes are measured with the real tokenizer, or with a documented estimate.
- Code fences and tables are never split.
- Every table chunk has a header row.
- No chunk is empty, punctuation-only, or a bare heading.
- Duplicate and near-duplicate chunks are removed before indexing.
- Chunk ids are stable, so re-indexing updates instead of duplicating.

Print this page, tape it to the monitor, and delete any chunk that fails the list.
