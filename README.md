# oa-harvest

Acquire open-access research papers, then mine them for atomic,
quote-verified, page-anchored claims. Built for agent pipelines where every
claim a downstream agent reasons over needs to trace back to an exact
sentence on an exact page of a real, open-access PDF — not a paraphrase, not
a hallucinated citation.

Two stages, one convention: stable paper IDs and `[[PAGE n]]`-anchored text
connect them.

```
oa-harvest fetch        → data/papers/*.pdf, data/text/*.txt, data/metadata.jsonl
oa-harvest synthesize   → data/synthesis/claims.jsonl, data/synthesis/rejected.jsonl
```

See [PRODUCT.md](PRODUCT.md) for the problem this is solving and a concrete
walkthrough of how a researcher would use it. There's also a Claude Code
skill at [`.claude/skills/oa-harvest/`](.claude/skills/oa-harvest/SKILL.md)
that wraps this CLI, if you want Claude itself to run the workflow against
your own topic.

## Why this exists

Fetching papers and extracting PDF text is a solved problem — arXiv has an
API, Semantic Scholar has an API, pypdf extracts text. The part that's
*not* solved by gluing those together is trust: when an agent three stages
downstream says "this paper found X," can you actually check that, cheaply,
without re-reading the paper yourself?

`oa-harvest` answers that by construction:

- **Acquisition** never paraphrases. It writes plain extracted text with a
  `[[PAGE n]]` marker before every page, so any later stage can cite a page
  number that means something.
- **Synthesis** never free-associates a claim from memory. Every claim is
  extracted alongside a verbatim quote; a code-only check (`quote_check.py`)
  rejects any claim whose quote doesn't literally appear in the source chunk
  (whitespace-normalized) *before* it's allowed to reach a model at all. A
  second model call — the Judge — sees only the claim and its quote, in a
  fresh context with no access to the source chunk or paper, and either
  confirms the claim is a faithful, atomic, correctly-labeled restatement or
  rejects it with a specific reason (`overstated`, `hedging_changed`,
  `unsupported`, `not_atomic`, `mislabeled`).

Nothing here guarantees the *paper* is right. It guarantees that what the
pipeline reports about the paper is traceable back to it.

## Install

```bash
pip install -e ".[synthesis,ui]"
```

Requires Python 3.11+. `selenium` uses Selenium Manager, which resolves a
matching headless Chrome driver automatically — no manual driver install.

## Stage 1 — `oa-harvest fetch`

```bash
oa-harvest fetch \
  --query '(abs:JEPA OR ti:JEPA) AND cat:cs.LG' \
  --max-results 20
```

- Searches the **arXiv** Atom API (`--query` is a real arXiv `search_query`
  expression — see the
  [arXiv API user manual](https://info.arxiv.org/help/api/user-manual.html#query_details)).
- Enriches each hit via the **Semantic Scholar** Graph API (DOI, citation
  count, open-access PDF URL). Works without a key; set `S2_API_KEY` for a
  higher rate limit — the unauthenticated tier's shared quota returns 429s
  readily, so the client retries with backoff either way.
- Falls back to **Selenium** (headless Chrome) only when a paper has a
  landing page but neither API yields a direct PDF URL — it loads the page
  and looks for an obvious open-access PDF link. It never attempts to get
  past a login, paywall, or CAPTCHA, and it checks `robots.txt` before
  fetching anything, same as the plain HTTP downloader.
- Writes:
  - `data/papers/<paper_id>.pdf`
  - `data/text/<paper_id>.txt` — plain text, `[[PAGE n]]` before each page
  - `data/metadata.jsonl` — one JSON record per paper: title, authors,
    abstract, year, venue, categories, arXiv ID, DOI, Semantic Scholar ID,
    citation count, source PDF URL and which source resolved it, local file
    paths, page count, and a `status` (`ok` / `no_pdf` / `download_failed` /
    `extract_failed`)

`paper_id` is the arXiv ID with any version suffix stripped (stable across
revisions); papers without one fall back to a short hash of the title.

A descriptive User-Agent is sent on every request, and `robots.txt` is
checked before any non-API fetch (arXiv's and Semantic Scholar's APIs are
intentionally rate-limited by the client regardless — see
`oa_harvest/acquisition/http_utils.py`).

## Stage 2 — `oa-harvest synthesize`

```bash
export SYNTH_MODEL=sonnet      # claude CLI alias: sonnet / opus / haiku / fable
oa-harvest synthesize --paper-id arxiv:2307.12698 --max-chunks 3   # cheap trial
oa-harvest synthesize                                               # full run
```

Reads whatever `oa-harvest fetch` left in `data/metadata.jsonl` — no paper
list to maintain by hand. For each paper:

1. **Chunk** — fixed 2048-token windows (`tiktoken`, `cl100k_base`, used only
   for deterministic chunk boundaries), each tagged with the page its first
   token falls on.
2. **Extract** — one model call per chunk, up to 5 atomic claims, each with a
   `claim_type`, a `strength_as_stated` (matching the authors' own hedging,
   not the model's opinion of the claim), and a verbatim `quote`.
3. **Quote check** — pure code, no model call: reject if the quote isn't
   found in the chunk after whitespace normalization.
4. **Judge** — a fresh-context call seeing only
   `claim_text`/`claim_type`/`strength_as_stated`/`quote`, never the source
   chunk or paper. Keeps only `faithful` verdicts.

Model calls shell out to the already-authenticated local `claude` CLI
(`claude -p --output-format json`) rather than an `ANTHROPIC_API_KEY` — if
you have Claude Code installed and logged in, there's nothing else to
configure. A `TOKEN_CAP` / `COST_CAP_USD` (env vars, default 500,000 tokens /
$3) stops the run cleanly before starting further work once hit; output
files are flushed line-by-line, so a capped or interrupted run still leaves
valid partial results.

Output: `data/synthesis/claims.jsonl` (accepted) and
`data/synthesis/rejected.jsonl` (rejected, with a `reason`).

## Browsing results

```bash
streamlit run app.py
```

A small Streamlit UI to kick off synthesis runs with live progress and
browse/filter `claims.jsonl` and `rejected.jsonl` once they exist.

## Design notes / known limits

- **Open access only.** No login walls, paywalls, or CAPTCHA bypass,
  anywhere in the pipeline — `fetch` and the Selenium fallback both check
  `robots.txt` first and give up cleanly if a PDF isn't freely reachable.
- **Sources are arXiv + Semantic Scholar only** for now. Widening to
  OpenAlex, Unpaywall, or publisher APIs is a natural v1 extension, not
  something this v0 tries to pre-empt.
- **Synthesis correctness is bounded by the quote, not the paper.** A
  faithful-to-the-quote claim can still be faithful to a sentence the
  authors later walk back three pages later — this pipeline doesn't attempt
  cross-passage consistency checking.
- **The Judge model can be wrong.** It catches overstatement/mislabeling at
  the single-claim level; it has no ground truth beyond the quote it's shown.

## Tests

```bash
pytest tests/
```

All HTTP calls (arXiv, Semantic Scholar, PDF downloads) and `claude` CLI
calls are mocked — the suite makes no network calls and needs no API keys or
local Claude Code session to run.

## License

MIT — see [LICENSE](LICENSE).
