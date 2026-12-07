# rag-chunk-lint

Lint the chunks you are about to embed, before you pay to embed them. One command finds the
chunks that lost their code fence, tables that arrived without a header, sentences cut at the
boundary, chunks over your token budget, and duplicate bloat that will crowd out your retrieval
results.

```console
$ rag-chunk-lint examples/chunks-bad.jsonl --secrets
examples/chunks-bad.jsonl  (13 chunks from 1 source(s))

Token length (estimate)
  min 0   p50 31   p95 376   max 840   mean 93.2   total 1,211

Rules
code    severity  count  rule
RCL001  error         1  code-fence
RCL002  warning       2  markdown-table
RCL003  warning       2  mid-sentence-cut
RCL004  mixed         5  token-budget
RCL005  error         1  empty-chunk
RCL006  error         1  duplicate-chunk
RCL007  warning       1  orphan-heading
RCL008  warning       2  content-hygiene

Issues (4 error(s), 11 warning(s))
  WARNING cut-a                  RCL003  chunk ends mid-sentence (no terminal punctuation before the next chunk)
  WARNING cut-b                  RCL003  chunk starts mid-sentence (lowercase first character)
  ERROR   broken-fence           RCL001  unclosed code fence: 1 fence marker(s) in this chunk
                                   the split cut a fenced code block in half; keep code blocks atomic
  WARNING table-body             RCL002  table rows without a header/separator row
                                   a Markdown table rendered from this chunk will show as plain text
  WARNING orphan-heading         RCL007  orphan heading chunk: the heading has no body text
                                   retrieving this chunk returns a title with no content
  ERROR   blank                  RCL005  empty chunk (no text)
  ERROR   intro-again            RCL006  exact duplicate of chunk intro (chunks-bad.jsonl#0)
  ERROR   too-big                RCL004  840 est. tokens > --max-tokens 512 (over by 328)
  WARNING leaky                  RCL008  possible secret in chunk text: AWS access key (value not printed)
  ...
```

Python 3.9+. Standard library only. No API key, no network, no embedding model.

## Install

```bash
pip install git+https://github.com/Gamttae/rag-chunk-lint.git
```

Or run it from a checkout: `python -m rag_chunk_lint chunks.jsonl`.

## What it checks

| Code | Severity | Catches |
| --- | --- | --- |
| `RCL001` | error | Code fence opened and never closed (or closed with no opener) inside one chunk |
| `RCL002` | warning | Markdown table rows without a header/separator, or a table that starts with the separator |
| `RCL003` | warning | Chunk ends mid-sentence (no terminal punctuation) or starts with a lowercase continuation |
| `RCL004` | error / warning | Chunk over `--max-tokens`, or under `--min-tokens` |
| `RCL005` | error | Empty, whitespace-only, or punctuation-only chunk |
| `RCL006` | error / warning | Exact duplicate (global) or near-duplicate by shingle Jaccard (`--max-dup-ratio`) |
| `RCL007` | warning | Heading-only chunk, or chunk that ends on a heading whose body is next |
| `RCL008` | warning | Control characters, `U+FFFD` from broken encoding, and with `--secrets` secret-looking strings |

Every finding names the chunk id and its source location, so you can jump straight to the row.
`--disable RCL003,RCL006` turns rules off; `--secrets` is the only opt-in rule.

## Inputs

Point it at chunks you already produced:

```jsonc
// .jsonl - one object per line; .json - an array, or {"chunks": [...]}
{"id": "doc-1#0", "text": "Chunk text...", "metadata": {"source": "doc-1"}}
```

`text`, `content`, `page_content`, `chunk`, `body` and `document` are accepted as the text
field; `id`, `chunk_id`, `doc_id` and `key` as the id. A record without an id gets
`file.jsonl#3`. Metadata is taken from `metadata` (or `meta`), otherwise from the remaining
fields.

Or point it at raw `.md` / `.txt` files or a directory, and let it chunk with one of the
built-in strategies:

```bash
rag-chunk-lint docs/ --strategy markdown --chunk-size 400 --max-tokens 500
rag-chunk-lint docs/ --strategy recursive --overlap 50      # default: auto
```

`--strategy auto` (the default) uses `markdown` for `.md` files and `recursive` for everything
else. `--glob '*.md,*.mdx'` changes which files a directory scan picks up.

| Strategy | Behaviour |
| --- | --- |
| `fixed` | Hard character split at the token budget (the baseline that breaks things) |
| `sentence` | Packs whole sentences, never splitting one |
| `markdown` | Section-aware: keeps headings with their section, code fences, tables and lists atomic; oversized blocks stay whole instead of being cut |
| `recursive` | Paragraphs, then sentences, then words, then characters, merged up to the budget |

## Benchmark chunking strategies

Chunk quality is a strategy decision. Compare them on your own document:

```console
$ rag-chunk-lint bench examples/handbook.md --chunk-size 300 --overlap 50
Strategy comparison  examples/handbook.md  (chunk size 300 est. tokens, overlap 50)

strategy   chunks  avg tok  p50  p95  max  total  errors  warn  top rule
fixed           5    253.2  299  307  309  1,266       3     6  RCL003 x5
sentence        5    245.2  249  288  288  1,226       1     2  RCL002 x2
markdown        9    119.1  115  180  194  1,072       0     0  -
recursive       5    238.6  249  286  288  1,193       0     2  RCL003 x1
```

The markdown strategy is the only one that produces no lint findings on this document: fixed
and recursive cuts fall inside sentences, and the sentence strategy saws through tables.
`--inject-headings` prepends the heading path (`Retrieval Handbook > Chunk sizing`) to
follow-up chunks of a section; the extra tokens show up in the totals.

### Evaluate retrieval with your own questions

Chunk shape is only a proxy. Point `bench` at a query set and it also measures whether each
strategy's chunks are *findable*: every strategy is indexed with a small BM25 model (standard
library only) and scored with Recall@k and MRR against the answer text each query names.

```console
$ rag-chunk-lint bench examples/handbook.md --chunk-size 300 --overlap 50 \
    --queries examples/queries.jsonl
Strategy comparison  examples/handbook.md  (chunk size 300 est. tokens, overlap 50)
Retrieval  examples/queries.jsonl  (7 queries, top-3, BM25 lexical)

strategy   chunks  avg tok  p50  p95  max  total  errors  warn  top rule   recall@3   MRR  hit score
fixed           5    253.2  299  307  309  1,266       3     6  RCL003 x5      1.00  0.86       5.89
sentence        5    245.2  249  288  288  1,226       1     2  RCL002 x2      1.00  0.90       6.38
markdown        9    119.1  115  180  194  1,072       0     0  -              1.00  0.93       8.77
recursive       5    238.6  249  286  288  1,193       0     2  RCL003 x1      0.86  0.86       5.87
```

Every query record needs the question plus the text that identifies the right chunk:

```jsonc
// .jsonl - one object per line; .json - an array or {"queries": [...]}
{"id": "q1", "query": "What target token range do product docs need?", "expected": "300 - 500"}
{"id": "q2", "query": "Which rule catches table rows without a header?", "keywords": ["RCL002", "header"]}
```

- `query` (also `question`, `q`) is the search string.
- `expected` (also `answer_substrings`, `expected_substrings`) takes a string or a list; a
  retrieved chunk counts when it contains **any** of them, case-insensitively and with
  whitespace collapsed.
- `keywords` takes a string or a list; a chunk counts when it contains **all** of them.

`--top-k N` (default 3) sets how many chunks the retriever returns. `--markdown` prints the
same table as a Markdown table, and `--json` adds a `queries` object plus a `retrieval` block
per strategy (`hits`, `recall_at_k`, `mrr`, `mean_hit_score`). Without `--queries`, `bench`
behaves exactly as before.

## CI gate

```bash
rag-chunk-lint chunks.jsonl --check
```

| Exit code | Meaning |
| --- | --- |
| 0 | Report produced; with `--check`, the gate passed |
| 2 | `--check` failed: any error-severity issue, or any duplicate finding |
| 3 | Input unreadable, unsupported format, or an invalid option value |

Use it before the embedding job:

```yaml
- name: Lint retrieval chunks
  run: |
    pip install git+https://github.com/Gamttae/rag-chunk-lint.git
    rag-chunk-lint data/chunks.jsonl --max-tokens 512 --check
```

## JSON output

`--json` (on both `lint` and `bench`) emits a stable document:
`summary.tokens {min,p50,p95,max,mean,total}`, `summary.issues {errors,warnings,by_code}`,
`issues[] {code,rule,severity,chunk_id,source,index,location,message,detail}`, and the options
that produced it. Chunk text itself is not included — ids are enough to join back.
`bench --json` also carries `queries {path,count,top_k,retriever}` (or `null`) and a
`retrieval {queries,top_k,hits,recall_at_k,mrr,mean_hit_score}` block per strategy when
`--queries` is used.

## Token estimate

Sizes are estimates, and the report always says so:

- CJK characters (hangul, kana, hanzi): **1.5 characters per token**
- everything else: **4 characters per token**
- whitespace is free

These are the constants most RAG pipelines assume before they own a tokenizer. Set
`--max-tokens` from your embedding model's real limit and leave headroom: for English the
estimate is usually within 10–15 percent, for code it under-counts, for CJK it is close.

## Caveats and limits

- **It is a linter, not a semantic judge.** It cannot tell that a chunk is off-topic or that a
  pronoun lost its antecedent. It catches structural damage that is cheap to detect and
  expensive to discover after indexing.
- **RCL003 is a heuristic.** Legal citations, equations ending in a symbol, list continuations
  and tables written without pipes can be flagged. Disable the rule or tune your data rather
  than trusting the warning blindly.
- **RCL002 understands pipe tables only.** HTML tables, CSV blocks and setext headings are not
  modelled.
- **The Markdown parser is a subset.** Fenced code (``` and ~~~), ATX headings, pipe tables,
  lists and paragraphs. Nested structures are treated as text; a code fence inside a list may
  be attached to the list block.
- **Duplicates are lexical.** Exact duplicates are found globally after case/whitespace
  normalisation. Near-duplicates use word 3-gram (or character 3-gram) Jaccard and, by default,
  only neighbouring chunks, which catches overlap bloat cheaply. `--dup-scope all` compares
  every pair and is quadratic — fine for thousands of chunks, not for millions.
- **Overlap is not a duplicate.** A window overlap well below `--max-dup-ratio` is intended and
  will not be flagged; raise `--max-dup-ratio` if your overlap is aggressive.
- **Secret detection is pattern-based.** AWS keys, private-key headers, GitHub/Slack/OpenAI-style
  tokens and `password=`/`api_key=` assignments. The matched value is never printed, but the
  pattern is not a substitute for a real secret scanner.
- **Everything is loaded into memory.** Chunk text and token counts are held at once; split
  multi-gigabyte corpora before linting.
- **The benchmark measures chunk shape by default.** Without `--queries` it reports size and
  lint findings, not retrieval quality. With `--queries` it adds Recall@k, MRR and a mean hit
  score from a BM25 lexical retriever — an honest lower bound, not a substitute for evaluating
  your real embedding model. Paraphrases and synonyms that embeddings would match can miss
  here, and BM25 rewards chunks that repeat the answer words, which can favour overlap.
- **`expected` matching is literal.** The reference text must appear in the chunk after
  case-folding and whitespace collapsing; a paraphrase ("five times smaller" vs "a fifth of
  the size") will not match. Keep `expected` short and verbatim.

## Examples

`examples/chunks-bad.jsonl` is a deliberately broken chunk set (one issue of each kind),
`examples/handbook.md` is a clean Markdown document used for the benchmark above, and
`examples/queries.jsonl` is a seven-question evaluation set written against that handbook. Both are
small and meant to be edited as you try the rules.

## License

MIT
