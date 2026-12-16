import json
import os
from importlib import resources


def _default_papers(metadata_path: str = "data/metadata.jsonl") -> list[dict]:
    """Build the paper list straight from the acquisition stage's own
    metadata.jsonl, so this stage never hardwires which papers exist —
    whatever `oa-harvest fetch` pulled down is what gets synthesized."""
    if not os.path.exists(metadata_path):
        return []
    papers = []
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("status") != "ok" or not row.get("text_path"):
                continue
            papers.append({"paper_id": f"arxiv:{row['paper_id']}", "text_path": row["text_path"]})
    return papers


PAPERS = _default_papers()

# Model values are `claude` CLI aliases (sonnet/opus/haiku/fable) — the
# pipeline reasons via the local authenticated CLI session rather than a raw
# ANTHROPIC_API_KEY. See oa_harvest/synthesis/llm.py.
SYNTH_MODEL = os.environ.get("SYNTH_MODEL", "sonnet")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", SYNTH_MODEL)
TOKEN_CAP = int(os.environ.get("TOKEN_CAP", "500000"))
COST_CAP_USD = float(os.environ.get("COST_CAP_USD", "3.0"))

CHUNK_TOKENS = 2048
MAX_CLAIMS_PER_CHUNK = 5
PAGE_MARKER_PATTERN = r"\[\[PAGE (\d+)\]\]"

OUTPUT_DIR = "data/synthesis"
CLAIMS_PATH = os.path.join(OUTPUT_DIR, "claims.jsonl")
REJECTED_PATH = os.path.join(OUTPUT_DIR, "rejected.jsonl")

_PROMPTS_DIR = resources.files("oa_harvest.synthesis") / "prompts"
EXTRACT_PROMPT_PATH = str(_PROMPTS_DIR / "extract.txt")
JUDGE_PROMPT_PATH = str(_PROMPTS_DIR / "judge.txt")

CLAIM_TYPES = (
    "empirical_result",
    "method_description",
    "stated_limitation",
    "background_citation",
    "authors_interpretation",
)
STRENGTH_LEVELS = ("definitive", "hedged", "speculative")
JUDGE_VERDICTS = (
    "faithful",
    "overstated",
    "hedging_changed",
    "unsupported",
    "not_atomic",
    "mislabeled",
)
