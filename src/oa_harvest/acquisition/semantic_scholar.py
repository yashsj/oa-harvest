from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from .http_utils import RateLimiter, new_session

S2_API_BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = "title,externalIds,citationCount,venue,year,openAccessPdf,isOpenAccess"

# The unauthenticated S2 tier shares a very tight global quota and returns
# 429s readily; an API key raises that substantially. We keep a conservative
# floor either way and retry with backoff on 429.
_rate_limiter = RateLimiter(min_interval_seconds=1.0 if os.environ.get("S2_API_KEY") else 3.0)
_MAX_RETRIES = 3


@dataclass
class S2Result:
    s2_paper_id: Optional[str]
    doi: Optional[str]
    citation_count: Optional[int]
    venue: Optional[str]
    year: Optional[int]
    open_access_pdf_url: Optional[str]
    is_open_access: Optional[bool]


def _headers() -> dict:
    api_key = os.environ.get("S2_API_KEY")
    if api_key:
        return {"x-api-key": api_key}
    return {}


def lookup_by_arxiv_id(arxiv_id: str) -> Optional[S2Result]:
    """Enrich metadata via the Semantic Scholar Graph API using an arXiv ID.
    Works without an API key (lower rate limit); uses S2_API_KEY if set.
    Returns None on any failure so callers can fall back gracefully.
    """
    session = new_session()
    session.headers.update(_headers())
    url = f"{S2_API_BASE}/paper/arXiv:{arxiv_id}"
    try:
        data = None
        for attempt in range(_MAX_RETRIES):
            _rate_limiter.wait("api.semanticscholar.org")
            resp = session.get(url, params={"fields": FIELDS}, timeout=20)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 5 * (attempt + 1)))
                time.sleep(retry_after)
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            break
        if data is None:
            return None
    except Exception:
        return None

    external_ids = data.get("externalIds") or {}
    oa_pdf = data.get("openAccessPdf") or {}

    return S2Result(
        s2_paper_id=data.get("paperId"),
        doi=external_ids.get("DOI"),
        citation_count=data.get("citationCount"),
        venue=data.get("venue") or None,
        year=data.get("year"),
        open_access_pdf_url=oa_pdf.get("url"),
        is_open_access=data.get("isOpenAccess"),
    )
