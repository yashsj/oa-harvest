# oa-harvest — product proposal

## The problem

Agents that reason over research papers — literature-review assistants,
research copilots, citation checkers — have a trust problem, not a
capability problem. Any current model can summarize a PDF. None of them can
tell you, after the fact, whether a specific sentence in that summary is
something the paper actually said or something the model filled in because
it sounded right. The failure mode isn't obviously wrong output; it's
*plausible* output that silently drifts from the source, three or four
inference hops downstream of the PDF, where nobody is checking anymore.

This matters most exactly where it's used most: a researcher scanning 20
papers to answer "has anyone shown X" doesn't want a paragraph that sounds
authoritative. They want to know who said it, in what words, on what page —
so they can decide for themselves whether it holds up.

## The bet

Traceability has to be a property of the pipeline, not a disclaimer at the
end of it. So every claim this tool produces carries its own verbatim quote
and page number, and that quote is checked in *code* — not asked of another
model — before a claim is even allowed to reach a human. A second model
pass (the Judge) then checks the claim against the quote alone, in a fresh
context with no access to the source paper, and will reject a claim that
overstates, mislabels, bundles multiple assertions, or changes the authors'
own hedging. The result is extractive by construction: what you get back is
never more confident than what the paper actually wrote.

Nothing here checks whether the *paper* is right. It checks that what the
tool reports about the paper is checkable, cheaply, by anyone — not just
trusted because a model said so.

## What's built today (v0)

```
oa-harvest fetch        → data/papers/*.pdf, data/text/*.txt, data/metadata.jsonl
oa-harvest synthesize   → data/synthesis/claims.jsonl, data/synthesis/rejected.jsonl
streamlit run app.py    → browse + a claim-landscape map
```

- **Fetch** — arXiv + Semantic Scholar, open-access only, no paywall/login
  bypass anywhere in the pipeline.
- **Synthesize** — chunk → extract (≤5 atomic claims/chunk, each with a
  verbatim quote) → quote-check (code, not a model) → judge (fresh context,
  quote-only). Reasons via the local authenticated `claude` CLI, so there's
  no API key to provision to try it.
- **Browse** — a small Streamlit app: run the pipeline with live progress,
  filter accepted/rejected claims, and a **claim landscape** — every
  accepted claim projected by topic and clustered, so cross-paper patterns
  (where five papers agree, where one paper is the only source for an
  entire claim) are visible at a glance instead of buried in 20 separate
  PDFs.

## How a researcher would use this today

Say you're surveying self-supervised world-model papers (the corpus this
repo was built and tested against — 20 JEPA-family papers) and you want to
answer: *which claims are actually backed by more than one paper, and which
are a single paper's unverified interpretation?*

1. `oa-harvest fetch --query '(abs:JEPA OR ti:JEPA) AND cat:cs.LG' --max-results 20`
   pulls the papers, extracts page-marked text, and writes metadata — no
   manual PDF wrangling.
2. `oa-harvest synthesize` mines every paper into atomic, quote-verified
   claims. You don't read 20 papers to find "does anyone report a specific
   number for X" — you grep (or filter in the UI) for `claim_type ==
   empirical_result` and get every reported number, each with the exact
   sentence and page it came from.
3. `streamlit run app.py` → **Claim landscape** tab shows every claim
   clustered by topic. A tight cluster spanning five different `paper_id`s
   is corroborated; a cluster of one is a single paper's claim that nothing
   else here confirms. Click any point to read the exact quote before
   citing it.
4. Every claim you end up citing already carries its `page` and verbatim
   `quote` — the citation-checking step that normally happens (or doesn't)
   after the fact is already done.

The value isn't "summarize papers faster." Summarizing was never the
bottleneck. The bottleneck was trusting the summary enough to act on it —
this collapses that gap by making every claim self-checking.

## Known limits (intentionally out of scope for v0)

- **Sources**: arXiv + Semantic Scholar only. OpenAlex, Unpaywall, publisher
  APIs are a natural v1 widening, not something v0 tries to pre-empt.
- **No cross-passage consistency check.** A claim faithful to its quote can
  still be faithful to a sentence the same paper walks back three pages
  later — this doesn't do full-document reasoning, by design (that's a much
  larger trust surface to validate).
- **The Judge can be wrong.** It catches claim-vs-quote drift; it has no
  ground truth beyond the quote it's shown, and no mechanism (yet) to flag
  low-agreement verdicts for human review.
- **The claim landscape uses TF-IDF + SVD, not learned sentence embeddings**
  — enough to reveal topical structure over a few hundred short claims with
  zero model download, but a real embedding model is the obvious upgrade
  once the corpus is large enough that TF-IDF's lexical-overlap limitation
  starts to matter.

## Where this could go

- **Cross-paper claim linking**: not just "nearby in topic space" but an
  explicit model pass that labels two claims as agreeing, contradicting, or
  independently replicating — turning the landscape from a visual hint into
  a structured claim graph.
- **Citation-grade export**: a claim, its quote, its page, and its paper's
  metadata, formatted as a ready-to-paste citation — closing the loop from
  "I found this" to "I can cite this" with zero manual lookup.
- **Wider sources** once the single-source (arXiv) trust story is proven
  out, per the known limits above.

## Shipped: a Claude Code skill

`.claude/skills/oa-harvest/SKILL.md` wraps the CLI as a skill — any Claude
Code session with this repo cloned can run `/oa-harvest <topic>` and have
Claude turn a topic into an arXiv query, fetch, synthesize (with an
explicit cost call-out before spending real money on model calls), and
report back quote-cited claims instead of reasoning from training data. The
repo is the source of truth; the skill is a thin instruction layer, not a
fork of the logic.
