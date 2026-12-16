import json
from unittest.mock import MagicMock, patch

from oa_harvest.synthesis.judge import judge_claim
from oa_harvest.synthesis.llm import TokenBudget
from oa_harvest.synthesis.models import Claim
from oa_harvest.synthesis.quote_check import quote_found


def _mock_cli_result(result_text: str, is_error: bool = False):
    """Build a fake subprocess.CompletedProcess matching `claude -p
    --output-format json`'s stdout shape."""
    payload = {
        "is_error": is_error,
        "result": result_text,
        "total_cost_usd": 0.004,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = json.dumps(payload)
    proc.stderr = ""
    return proc


# --- quote check -------------------------------------------------------


def test_quote_check_accepts_exact_match():
    chunk = "The model achieves 92.3% accuracy on the held-out test set."
    quote = "The model achieves 92.3% accuracy on the held-out test set."
    assert quote_found(quote, chunk) is True


def test_quote_check_accepts_after_whitespace_normalization():
    chunk = "The model   achieves\n92.3% accuracy\ton the held-out test set."
    quote = "The model achieves 92.3% accuracy on the held-out test set."
    assert quote_found(quote, chunk) is True


def test_quote_check_rejects_missing_quote():
    chunk = "The model achieves 92.3% accuracy on the held-out test set."
    quote = "The model achieves 99.9% accuracy on the held-out test set."
    assert quote_found(quote, chunk) is False


def test_quote_check_rejects_empty_quote():
    chunk = "Some chunk text."
    assert quote_found("", chunk) is False


# --- judge verdict routing ---------------------------------------------


def _claim() -> Claim:
    return Claim(
        claim_text="The model achieves 92.3% accuracy.",
        claim_type="empirical_result",
        strength_as_stated="definitive",
        quote="our model achieves 92.3% accuracy",
    )


@patch("oa_harvest.synthesis.llm.subprocess.run")
def test_judge_routes_faithful_verdict(mock_run):
    mock_run.return_value = _mock_cli_result(
        '{"verdict": "faithful", "rationale": "Matches the quote."}'
    )
    budget = TokenBudget(cap=1000)

    verdict, rationale = judge_claim("sonnet", _claim(), budget)

    assert verdict == "faithful"
    assert rationale == "Matches the quote."
    assert budget.used == 15


@patch("oa_harvest.synthesis.llm.subprocess.run")
def test_judge_routes_non_faithful_verdict(mock_run):
    mock_run.return_value = _mock_cli_result(
        '{"verdict": "overstated", "rationale": "Quote is hedged, claim is not."}'
    )
    budget = TokenBudget(cap=1000)

    verdict, rationale = judge_claim("sonnet", _claim(), budget)

    assert verdict == "overstated"
    assert rationale == "Quote is hedged, claim is not."


@patch("oa_harvest.synthesis.llm.subprocess.run")
def test_judge_handles_invalid_json_gracefully(mock_run):
    mock_run.return_value = _mock_cli_result("not valid json at all")
    budget = TokenBudget(cap=1000)

    verdict, rationale = judge_claim("sonnet", _claim(), budget)

    assert verdict is None
    assert rationale == "judge_parse_error"


@patch("oa_harvest.synthesis.llm.subprocess.run")
def test_judge_handles_unrecognized_verdict_gracefully(mock_run):
    mock_run.return_value = _mock_cli_result(
        '{"verdict": "totally_made_up", "rationale": "n/a"}'
    )
    budget = TokenBudget(cap=1000)

    verdict, rationale = judge_claim("sonnet", _claim(), budget)

    assert verdict is None
    assert rationale == "judge_parse_error"
