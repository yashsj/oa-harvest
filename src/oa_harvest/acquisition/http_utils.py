from __future__ import annotations

import time
import urllib.robotparser as robotparser
from urllib.parse import urlparse

import requests

USER_AGENT = (
    "research-multi-agent-paper-bot/0.1 "
    "(open-access research pipeline; contact: sjawadek@stevens.edu)"
)

_robots_cache: dict[str, robotparser.RobotFileParser] = {}


def _robots_url(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}/robots.txt"

def is_allowed(url: str, user_agent: str = USER_AGENT) -> bool:
    """Check robots.txt for the given URL. Fails open (True) if robots.txt
    cannot be fetched or parsed, since that is the conservative default for
    sites with no robots.txt at all."""
    robots_url = _robots_url(url)
    parser = _robots_cache.get(robots_url)
    if parser is None:
        parser = robotparser.RobotFileParser()
        parser.set_url(robots_url)
        try:
            parser.read()
        except Exception:
            # Could not fetch robots.txt at all -> treat as unrestricted.
            _robots_cache[robots_url] = parser
            return True
        _robots_cache[robots_url] = parser
    try:
        return parser.can_fetch(user_agent, url)
    except Exception:
        return True


class RateLimiter:
    """Simple per-host minimum-interval rate limiter."""

    def __init__(self, min_interval_seconds: float):
        self.min_interval = min_interval_seconds
        self._last_call: dict[str, float] = {}

    def wait(self, host: str) -> None:
        now = time.monotonic()
        last = self._last_call.get(host)
        if last is not None:
            elapsed = now - last
            remaining = self.min_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_call[host] = time.monotonic()


def new_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session
