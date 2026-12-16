import json
import logging
import os
from dataclasses import asdict
from typing import Callable, Optional

from .chunking import chunk_text
from .config import (
    CLAIMS_PATH,
    COST_CAP_USD,
    JUDGE_MODEL,
    OUTPUT_DIR,
    PAPERS,
    REJECTED_PATH,
    SYNTH_MODEL,
    TOKEN_CAP,
)
from .extract import extract_claims
from .judge import judge_claim
from .llm import TokenBudget
from .quote_check import quote_found

logger = logging.getLogger(__name__)


class PaperStats:
    def __init__(self, paper_id: str):
        self.paper_id = paper_id
        self.extracted = 0
        self.accepted = 0
        self.rejected = 0


def run(
    paper_ids: list[str] | None = None,
    max_chunks: int | None = None,
    synth_model: str | None = None,
    judge_model: str | None = None,
    token_cap: int | None = None,
    cost_cap_usd: float | None = None,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Run the 4-step pipeline. progress_cb, if given, is called after every
    chunk and every claim with a small status dict — used by the Streamlit UI
    to render live progress without needing a background thread."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    synth_model = synth_model or SYNTH_MODEL
    judge_model = judge_model or JUDGE_MODEL
    budget = TokenBudget(
        cap=token_cap if token_cap is not None else TOKEN_CAP,
        cost_cap_usd=cost_cap_usd if cost_cap_usd is not None else COST_CAP_USD,
    )

    def notify(event: dict) -> None:
        if progress_cb is not None:
            progress_cb(event)

    papers = [p for p in PAPERS if paper_ids is None or p["paper_id"] in paper_ids]

    stats: dict[str, PaperStats] = {}
    stopped_early = False

    with open(CLAIMS_PATH, "w", encoding="utf-8") as claims_f, open(
        REJECTED_PATH, "w", encoding="utf-8"
    ) as rejected_f:
        for paper in papers:
            paper_id = paper["paper_id"]
            text_path = paper["text_path"]
            paper_stats = PaperStats(paper_id)
            stats[paper_id] = paper_stats

            if not os.path.exists(text_path):
                logger.warning("paper %s: text file missing at %s, skipping", paper_id, text_path)
                notify({"type": "paper_missing", "paper_id": paper_id, "path": text_path})
                continue

            if budget.exhausted():
                logger.warning("budget reached before starting paper %s, stopping", paper_id)
                stopped_early = True
                break

            with open(text_path, encoding="utf-8") as f:
                text = f.read()

            chunks = chunk_text(text)
            if max_chunks is not None:
                chunks = chunks[:max_chunks]

            notify({"type": "paper_start", "paper_id": paper_id, "num_chunks": len(chunks)})

            claim_counter = 0
            for chunk in chunks:
                if budget.exhausted():
                    logger.warning("budget reached mid-paper %s, stopping cleanly", paper_id)
                    stopped_early = True
                    break

                notify(
                    {
                        "type": "chunk_start",
                        "paper_id": paper_id,
                        "chunk_index": chunk.index,
                        "num_chunks": len(chunks),
                        "page": chunk.page,
                        "tokens_used": budget.used,
                        "cost_usd": budget.cost_usd,
                    }
                )

                claims = extract_claims(synth_model, chunk.text, budget)
                paper_stats.extracted += len(claims)

                for claim in claims:
                    if budget.exhausted():
                        stopped_early = True
                        break

                    if not quote_found(claim.quote, chunk.text):
                        paper_stats.rejected += 1
                        rejected_f.write(
                            json.dumps(
                                {
                                    "paper_id": paper_id,
                                    **asdict(claim),
                                    "page": chunk.page,
                                    "reason": "quote_not_found",
                                }
                            )
                            + "\n"
                        )
                        rejected_f.flush()
                        notify({"type": "claim_rejected", "paper_id": paper_id, "reason": "quote_not_found"})
                        continue

                    verdict, rationale = judge_claim(judge_model, claim, budget)

                    if verdict == "faithful":
                        claim_counter += 1
                        paper_stats.accepted += 1
                        claim_id = f"{paper_id}#c{claim_counter:03d}"
                        claims_f.write(
                            json.dumps(
                                {
                                    "claim_id": claim_id,
                                    "paper_id": paper_id,
                                    **asdict(claim),
                                    "page": chunk.page,
                                    "judge_verdict": verdict,
                                    "judge_rationale": rationale,
                                }
                            )
                            + "\n"
                        )
                        claims_f.flush()
                        notify({"type": "claim_accepted", "paper_id": paper_id, "claim_id": claim_id})
                    else:
                        paper_stats.rejected += 1
                        reason = verdict if verdict is not None else "judge_parse_error"
                        rejected_f.write(
                            json.dumps(
                                {
                                    "paper_id": paper_id,
                                    **asdict(claim),
                                    "page": chunk.page,
                                    "reason": reason,
                                    "judge_rationale": rationale,
                                }
                            )
                            + "\n"
                        )
                        rejected_f.flush()
                        notify({"type": "claim_rejected", "paper_id": paper_id, "reason": reason})

                notify(
                    {
                        "type": "chunk_done",
                        "paper_id": paper_id,
                        "chunk_index": chunk.index,
                        "num_chunks": len(chunks),
                        "tokens_used": budget.used,
                        "cost_usd": budget.cost_usd,
                    }
                )

                if stopped_early:
                    break

            notify(
                {
                    "type": "paper_done",
                    "paper_id": paper_id,
                    "extracted": paper_stats.extracted,
                    "accepted": paper_stats.accepted,
                    "rejected": paper_stats.rejected,
                }
            )

            if stopped_early:
                break

    return {
        "stats": stats,
        "tokens_used": budget.used,
        "cost_usd": budget.cost_usd,
        "stopped_early": stopped_early,
    }


def print_summary(result: dict) -> None:
    stats = result["stats"]
    print(f"{'paper_id':<24}{'extracted':>10}{'accepted':>10}{'rejected':>10}")
    for paper_id, s in stats.items():
        print(f"{paper_id:<24}{s.extracted:>10}{s.accepted:>10}{s.rejected:>10}")
    print("-" * 54)
    print(f"Total tokens used: {result['tokens_used']}")
    print(f"Total cost (USD): ${result['cost_usd']:.4f}")
    if result["stopped_early"]:
        print("NOTE: stopped early — budget cap reached.")
