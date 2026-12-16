import re

_WS_RE = re.compile(r"\s+")


def normalize(s: str) -> str:
    return _WS_RE.sub(" ", s).strip()


def quote_found(quote: str, chunk_text: str) -> bool:
    if not quote:
        return False
    return normalize(quote) in normalize(chunk_text)
