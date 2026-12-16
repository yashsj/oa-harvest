import json
import subprocess

# The Anthropic API key is hardwired off for this trial run. Instead, each
# "model call" shells out to the already-authenticated local `claude` CLI in
# headless print mode — this is real Claude reasoning, just routed through
# the CLI session instead of a raw API key. --system-prompt replaces the
# default Claude Code system prompt (no tool-use scaffolding, no skills) to
# keep each call small and cheap; --disallowedTools / --disable-slash-commands
# make sure it never tries to act, only to answer.
_SYSTEM_PROMPT = (
    "You are a JSON-only extraction/judging function. Output ONLY valid JSON "
    "matching the caller's instructions. No prose, no markdown fences, no "
    "explanation outside the JSON."
)


class TokenBudget:
    def __init__(self, cap: int, cost_cap_usd: float | None = None):
        self.cap = cap
        self.cost_cap_usd = cost_cap_usd
        self.used = 0
        self.cost_usd = 0.0

    def exhausted(self) -> bool:
        if self.used >= self.cap:
            return True
        if self.cost_cap_usd is not None and self.cost_usd >= self.cost_cap_usd:
            return True
        return False

    def add(self, input_tokens: int, output_tokens: int, cost_usd: float = 0.0) -> None:
        self.used += input_tokens + output_tokens
        self.cost_usd += cost_usd


def extract_json(text: str):
    """Parse a JSON value out of model output, tolerating ```json fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:]
        stripped = stripped.strip()
    return json.loads(stripped)


def call_json(
    model: str,
    prompt: str,
    budget: TokenBudget,
    timeout: int = 120,
):
    """Run one headless `claude -p` call, parse its JSON result, and record
    token usage + USD cost on the shared budget. Returns
    (parsed_json_or_None, raised_error_or_None)."""
    try:
        proc = subprocess.run(
            [
                "claude", "-p",
                "--system-prompt", _SYSTEM_PROMPT,
                "--disable-slash-commands",
                "--disallowedTools", "*",
                "--output-format", "json",
                "--model", model,
            ],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return None, exc

    if proc.returncode != 0:
        return None, RuntimeError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()[:300]}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return None, exc

    usage = payload.get("usage", {}) or {}
    budget.add(
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        payload.get("total_cost_usd", 0.0) or 0.0,
    )

    if payload.get("is_error"):
        return None, RuntimeError(str(payload.get("result"))[:300])

    try:
        return extract_json(payload.get("result", "")), None
    except (json.JSONDecodeError, ValueError) as exc:
        return None, exc
