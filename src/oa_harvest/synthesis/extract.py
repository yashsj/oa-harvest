import logging

from .config import CLAIM_TYPES, EXTRACT_PROMPT_PATH, STRENGTH_LEVELS
from .llm import TokenBudget, call_json
from .models import Claim

logger = logging.getLogger(__name__)

with open(EXTRACT_PROMPT_PATH, encoding="utf-8") as f:
    _EXTRACT_PROMPT_TEMPLATE = f.read()


def _valid_claim_dict(d: dict) -> bool:
    required = {"claim_text", "claim_type", "strength_as_stated", "quote"}
    if not required.issubset(d.keys()):
        return False
    if d["claim_type"] not in CLAIM_TYPES:
        return False
    if d["strength_as_stated"] not in STRENGTH_LEVELS:
        return False
    if not isinstance(d["claim_text"], str) or not isinstance(d["quote"], str):
        return False
    return True


def extract_claims(
    model: str,
    chunk_text: str,
    budget: TokenBudget,
) -> list[Claim]:
    """One model call per chunk. Returns [] on any parse/validation failure
    (logged, never raised) so one bad chunk never stops the run."""
    prompt = _EXTRACT_PROMPT_TEMPLATE.format(chunk_text=chunk_text)
    parsed, err = call_json(model, prompt, budget)

    if err is not None:
        logger.warning("extract: invalid JSON from model, skipping chunk: %s", err)
        return []
    if not isinstance(parsed, list):
        logger.warning("extract: expected a JSON array, got %r, skipping chunk", type(parsed))
        return []

    claims = []
    for item in parsed:
        if not isinstance(item, dict) or not _valid_claim_dict(item):
            logger.warning("extract: dropping malformed claim object: %r", item)
            continue
        claims.append(
            Claim(
                claim_text=item["claim_text"],
                claim_type=item["claim_type"],
                strength_as_stated=item["strength_as_stated"],
                quote=item["quote"],
            )
        )
    return claims
