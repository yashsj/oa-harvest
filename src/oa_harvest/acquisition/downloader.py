from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

import requests

from .http_utils import RateLimiter, is_allowed, new_session

logger = logging.getLogger(__name__)

_rate_limiter = RateLimiter(min_interval_seconds=2.0)


def download_pdf(url: str, dest_path: Path, session: requests.Session | None = None) -> bool:
    """Download a PDF to dest_path. Returns True on success.

    Respects robots.txt for the source host and applies a conservative
    per-host delay. Does not attempt to work around any auth wall: a
    non-PDF response (e.g. an HTML login page) is treated as failure.
    """
    if not is_allowed(url):
        logger.info("robots.txt disallows fetching %s; skipping", url)
        return False

    host = urlparse(url).netloc
    session = session or new_session()

    try:
        _rate_limiter.wait(host)
        resp = session.get(url, timeout=60, stream=True)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "").lower()
        first_chunk = next(resp.iter_content(chunk_size=5), b"")
        is_pdf = content_type.startswith("application/pdf") or first_chunk.startswith(b"%PDF")
        if not is_pdf:
            logger.info("URL %s did not return a PDF (content-type=%s)", url, content_type)
            return False

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            f.write(first_chunk)
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return True
    except requests.RequestException as exc:
        logger.info("Failed to download %s: %s", url, exc)
        return False
