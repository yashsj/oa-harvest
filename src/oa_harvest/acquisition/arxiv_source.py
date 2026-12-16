from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

from .http_utils import RateLimiter, new_session

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ARXIV_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}

# arXiv's own usage policy asks for no more than one request every ~3 seconds.
_rate_limiter = RateLimiter(min_interval_seconds=3.0)


@dataclass
class ArxivResult:
    arxiv_id: str  # without version suffix, e.g. "2301.08243"
    title: str
    authors: list[str]
    abstract: str
    published: Optional[str]
    year: Optional[int]
    categories: list[str]
    pdf_url: Optional[str]
    abs_url: Optional[str]
    doi: Optional[str]


def _clean(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _strip_version(raw_id: str) -> str:
    return re.sub(r"v\d+$", "", raw_id)


def search_arxiv(query: str, max_results: int = 20) -> list[ArxivResult]:
    """Query the arXiv Atom API and return parsed results.

    `query` is passed through as an arXiv `search_query` expression, e.g.
    '(abs:JEPA OR ti:JEPA) AND cat:cs.LG'.
    """
    session = new_session()
    results: list[ArxivResult] = []

    page_size = 100
    start = 0
    while len(results) < max_results:
        batch = min(page_size, max_results - len(results))
        params = {
            "search_query": query,
            "start": start,
            "max_results": batch,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        _rate_limiter.wait("export.arxiv.org")
        resp = session.get(ARXIV_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        entries = root.findall("atom:entry", ARXIV_NS)
        if not entries:
            break

        for entry in entries:
            raw_id_url = entry.findtext("atom:id", default="", namespaces=ARXIV_NS)
            raw_id = raw_id_url.rsplit("/", 1)[-1] if raw_id_url else ""
            if not raw_id:
                continue
            arxiv_id = _strip_version(raw_id)

            title = _clean(entry.findtext("atom:title", default="", namespaces=ARXIV_NS))
            abstract = _clean(entry.findtext("atom:summary", default="", namespaces=ARXIV_NS))
            published = entry.findtext("atom:published", default=None, namespaces=ARXIV_NS)
            year = int(published[:4]) if published else None

            authors = [
                _clean(a.findtext("atom:name", default="", namespaces=ARXIV_NS))
                for a in entry.findall("atom:author", ARXIV_NS)
            ]
            authors = [a for a in authors if a]

            categories = [
                c.attrib.get("term", "")
                for c in entry.findall("atom:category", ARXIV_NS)
                if c.attrib.get("term")
            ]

            pdf_url = None
            abs_url = None
            for link in entry.findall("atom:link", ARXIV_NS):
                rel = link.attrib.get("rel")
                title_attr = link.attrib.get("title")
                href = link.attrib.get("href")
                if title_attr == "pdf":
                    pdf_url = href
                elif rel == "alternate":
                    abs_url = href
            if pdf_url is None and arxiv_id:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
            if abs_url is None and arxiv_id:
                abs_url = f"https://arxiv.org/abs/{arxiv_id}"

            doi = entry.findtext("arxiv:doi", default=None, namespaces=ARXIV_NS)

            results.append(
                ArxivResult(
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=authors,
                    abstract=abstract,
                    published=published,
                    year=year,
                    categories=categories,
                    pdf_url=pdf_url,
                    abs_url=abs_url,
                    doi=doi,
                )
            )
            if len(results) >= max_results:
                break

        start += len(entries)
        if len(entries) < batch:
            break

    return results[:max_results]
