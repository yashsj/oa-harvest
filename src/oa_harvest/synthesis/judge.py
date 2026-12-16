import logging

from .config import JUDGE_PROMPT_PATH, JUDGE_VERDICTS
from .llm import TokenBudget, call_json
from .models import Claim

logger = logging.getLogger(__name__)

with open(JUDGE_PROMPT_PATH, encoding="utf-8") as f:
    _JUDGE_PROMPT_TEMPLATE = f.read()


def judge_claim(
    model: str,
    claim: Claim,
    budget: TokenBudget,
) -> tuple[str | None, str]:
    """A separate, fresh-context call (a brand-new `claude -p` process with no
    conversation history). Sees only claim_text/claim_type/strength_as_stated/
    quote — never the chunk or the paper. Returns (verdict_or_None,
    rationale). verdict is None on any parse failure."""
    prompt = _JUDGE_PROMPT_TEMPLATE.format(
        claim_text=claim.claim_text,
        claim_type=claim.claim_type,
        strength_as_stated=claim.strength_as_stated,
        quote=claim.quote,
    )
    parsed, err = call_json(model, prompt, budget)

    if err is not None:
        logger.warning("judge: invalid JSON from model, skipping claim: %s", err)
        return None, "judge_parse_error"
    if not isinstance(parsed, dict) or "verdict" not in parsed:
        logger.warning("judge: malformed judge response, skipping claim: %r", parsed)
        return None, "judge_parse_error"

    verdict = parsed["verdict"]
    rationale = parsed.get("rationale", "")
    if verdict not in JUDGE_VERDICTS:
        logger.warning("judge: unrecognized verdict %r, skipping claim", verdict)
        return None, "judge_parse_error"

    return verdict, rationale
