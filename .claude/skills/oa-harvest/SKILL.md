---
name: oa-harvest
description: Use when the user wants to survey or research a topic against real open-access papers rather than model memory — "what does the literature say about X", "survey papers on Y", "pull claims from arXiv on Z", "find what's actually been shown about W". Clones/installs the oa-harvest tool (https://github.com/yashsj/oa-harvest) if not already present, fetches open-access papers on the topic, mines them into atomic claims each backed by a verbatim quote and page number, and reports back — so every claim the user acts on traces to an exact sentence in a real paper instead of being paraphrased from training data.
---

# oa-harvest: traceable literature claim mining

## Why this skill exists

Answering "has anyone shown X" from memory risks citing a paper that said
something subtly different, or doesn't exist. This skill instead runs
`oa-harvest` (https://github.com/yashsj/oa-harvest), a two-stage pipeline:
fetch open-access papers on a topic, then mine every paper into atomic
claims where each claim carries a verbatim quote and page number, checked
in code before a second model pass (the Judge) either confirms it's a
faithful restatement of that quote or rejects it. Use the resulting
`claims.jsonl` as your source of truth for the topic — quote and cite from
it, don't paraphrase from your own training data once it exists.

## Prerequisites

- Python 3.11+ and `git` on the user's machine.
- The `claude` CLI itself, already authenticated in this environment —
  `synthesize` shells out to it (`claude -p`) instead of needing an
  `ANTHROPIC_API_KEY`. If `claude --version` fails, tell the user and stop;
  don't try to provision an API key as a substitute.

## Steps

### 1. Get the tool

Check whether a working checkout already exists (look for an `oa-harvest`
directory in the current project or a prior run's location before
cloning again):

```bash
git clone https://github.com/yashsj/oa-harvest.git
cd oa-harvest
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[synthesis,ui]"
```

### 2. Turn the user's topic into an arXiv query

`fetch` takes a real arXiv `search_query` expression, not free text — see
https://info.arxiv.org/help/api/user-manual.html#query_details. Build one
from the user's topic yourself (combine `abs:`/`ti:` terms with `OR`, AND a
category filter with `cat:`), e.g. for "world models for autonomous
driving":

```
(abs:"world model" OR ti:"world model") AND (cat:cs.LG OR cat:cs.RO OR cat:cs.CV)
```

Confirm the query and `--max-results` with the user if the topic is broad
enough that 20 results could be a poor sample — otherwise default to 20.

### 3. Fetch

```bash
oa-harvest fetch --query '<query from step 2>' --max-results 20
```

This is free (arXiv + Semantic Scholar APIs, no model calls) and writes
`data/papers/`, `data/text/`, `data/metadata.jsonl`.

### 4. Synthesize — tell the user this costs real money before running it

`synthesize` reasons via the local `claude` CLI — **every chunk and every
claim is a real, separately-billed call**, on the order of a few cents to a
few dollars for a 20-paper batch depending on paper length and chunk limit.
Before running it broadly:

- Tell the user roughly what it'll cost and ask before running the full
  corpus — this is the same real-money caution as any other paid API call,
  just routed through the CLI instead of a key.
- Start cheap to validate: `oa-harvest synthesize --paper-id <one id> --max-chunks 3`.
- For the full run, set a cost cap so it stops cleanly rather than
  surprising anyone: `COST_CAP_USD=5 oa-harvest synthesize --max-chunks 3`.
- Never background multiple `synthesize` invocations against the same
  output directory at once — it overwrites `claims.jsonl`/`rejected.jsonl`
  at the start of each run, and concurrent writers will interleave and
  corrupt both files.

### 5. Report back

Read `data/synthesis/claims.jsonl`. Summarize counts by `claim_type` and by
`paper_id`, and when you answer the user's actual research question, quote
directly from `claim_text`/`quote` and cite `paper_id` + `page` — don't
reach for your own training-data knowledge of the topic once real claims
exist to cite instead. Mention `data/synthesis/rejected.jsonl` if the user
asks why something they expected isn't there — a claim can be rejected for
`quote_not_found` or a Judge verdict (`overstated`, `hedging_changed`,
`unsupported`, `not_atomic`, `mislabeled`), which is itself informative
(e.g. a cluster of `overstated` rejections on one paper is worth flagging).

### 6. Optional: the claim-landscape browser

Offer — don't launch unasked, since it starts a local server —
`streamlit run app.py`. Its **Claim landscape** tab clusters claims by
topic across papers, which is the fastest way to see whether multiple
papers corroborate a claim or only one paper makes it.

## Known limits to pass on to the user

- Open-access only: arXiv + Semantic Scholar, no paywalled papers.
- A claim can be faithful to its quote while the same paper contradicts
  that quote elsewhere — this doesn't do full-document consistency
  checking. Treat each claim as "the paper says this, in this one place,"
  not "the paper's final position."
- The Judge catches claim-vs-quote drift, not claim-vs-truth.
