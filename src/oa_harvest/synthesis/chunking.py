import re

import tiktoken

from .config import CHUNK_TOKENS, PAGE_MARKER_PATTERN
from .models import Chunk

_PAGE_RE = re.compile(PAGE_MARKER_PATTERN)
_ENCODING = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_tokens: int = CHUNK_TOKENS) -> list[Chunk]:
    """Split text into fixed-size, non-overlapping token windows, tagging
    each window with the page it starts on (per [[PAGE n]] markers)."""
    parts = _PAGE_RE.split(text)

    token_page_pairs: list[tuple[int, int]] = []
    current_page = 1
    if parts[0]:
        token_page_pairs.extend((tok, current_page) for tok in _ENCODING.encode(parts[0]))

    i = 1
    while i < len(parts):
        current_page = int(parts[i])
        segment = parts[i + 1] if i + 1 < len(parts) else ""
        token_page_pairs.extend((tok, current_page) for tok in _ENCODING.encode(segment))
        i += 2

    chunks: list[Chunk] = []
    for start in range(0, len(token_page_pairs), chunk_tokens):
        window = token_page_pairs[start : start + chunk_tokens]
        if not window:
            continue
        token_ids = [tok for tok, _ in window]
        chunk_page = window[0][1]
        chunks.append(
            Chunk(index=len(chunks), page=chunk_page, text=_ENCODING.decode(token_ids))
        )
    return chunks
