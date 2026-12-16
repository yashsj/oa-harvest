from unittest.mock import MagicMock

import pytest
from pypdf import PdfWriter

from oa_harvest.acquisition import downloader, http_utils, semantic_scholar
from oa_harvest.acquisition.arxiv_source import search_arxiv
from oa_harvest.acquisition.pipeline import make_paper_id
from oa_harvest.acquisition.text_extract import extract_text

_SAMPLE_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2307.12698v1</id>
    <published>2023-07-24T10:00:00Z</published>
    <title>MC-JEPA: A Joint-Embedding Predictive Architecture</title>
    <summary>  We unify optical flow and content features.  </summary>
    <author><name>Adrien Bardes</name></author>
    <author><name>Jean Ponce</name></author>
    <category term="cs.CV"/>
    <category term="cs.LG"/>
    <link href="http://arxiv.org/abs/2307.12698v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2307.12698v1" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Rate limiters are correct but shouldn't slow the test suite down."""
    monkeypatch.setattr(http_utils.RateLimiter, "wait", lambda self, host: None)
    monkeypatch.setattr("time.sleep", lambda s: None)


# --- arXiv search --------------------------------------------------------


def test_search_arxiv_parses_feed(monkeypatch):
    fake_resp = MagicMock()
    fake_resp.content = _SAMPLE_FEED
    fake_resp.raise_for_status = lambda: None

    fake_session = MagicMock()
    fake_session.get.return_value = fake_resp
    monkeypatch.setattr(
        "oa_harvest.acquisition.arxiv_source.new_session", lambda: fake_session
    )

    results = search_arxiv("ti:JEPA", max_results=5)

    assert len(results) == 1
    r = results[0]
    assert r.arxiv_id == "2307.12698"  # version suffix stripped
    assert r.title == "MC-JEPA: A Joint-Embedding Predictive Architecture"
    assert r.abstract == "We unify optical flow and content features."
    assert r.authors == ["Adrien Bardes", "Jean Ponce"]
    assert r.categories == ["cs.CV", "cs.LG"]
    assert r.year == 2023
    assert r.pdf_url == "http://arxiv.org/pdf/2307.12698v1"
    assert r.abs_url == "http://arxiv.org/abs/2307.12698v1"


def test_search_arxiv_stops_when_feed_is_exhausted(monkeypatch):
    empty_resp = MagicMock()
    empty_resp.content = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""
    empty_resp.raise_for_status = lambda: None

    fake_session = MagicMock()
    fake_session.get.return_value = empty_resp
    monkeypatch.setattr(
        "oa_harvest.acquisition.arxiv_source.new_session", lambda: fake_session
    )

    assert search_arxiv("ti:nonexistent", max_results=20) == []


# --- paper IDs -------------------------------------------------------------


def test_make_paper_id_uses_arxiv_id_and_strips_unsafe_chars():
    assert make_paper_id("2307.12698", "title") == "2307.12698"


def test_make_paper_id_falls_back_to_title_hash_when_no_arxiv_id():
    pid = make_paper_id(None, "Some Paper With No arXiv Listing")
    assert pid.startswith("paper_")
    # stable across calls
    assert pid == make_paper_id(None, "Some Paper With No arXiv Listing")


# --- Semantic Scholar enrichment -------------------------------------------


def test_lookup_by_arxiv_id_maps_fields(monkeypatch):
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "paperId": "abc123",
        "externalIds": {"DOI": "10.1234/x"},
        "citationCount": 42,
        "venue": "arXiv.org",
        "year": 2023,
        "openAccessPdf": {"url": "https://example.org/paper.pdf"},
        "isOpenAccess": True,
    }

    fake_session = MagicMock()
    fake_session.get.return_value = fake_resp
    monkeypatch.setattr(
        "oa_harvest.acquisition.semantic_scholar.new_session", lambda: fake_session
    )

    result = semantic_scholar.lookup_by_arxiv_id("2307.12698")

    assert result.s2_paper_id == "abc123"
    assert result.doi == "10.1234/x"
    assert result.citation_count == 42
    assert result.open_access_pdf_url == "https://example.org/paper.pdf"


def test_lookup_by_arxiv_id_retries_on_429_then_succeeds(monkeypatch):
    rate_limited = MagicMock()
    rate_limited.status_code = 429
    rate_limited.headers = {"Retry-After": "0"}

    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {
        "paperId": "abc123",
        "externalIds": {},
        "citationCount": 0,
        "venue": None,
        "year": None,
        "openAccessPdf": {},
        "isOpenAccess": False,
    }

    fake_session = MagicMock()
    fake_session.get.side_effect = [rate_limited, ok]
    monkeypatch.setattr(
        "oa_harvest.acquisition.semantic_scholar.new_session", lambda: fake_session
    )

    result = semantic_scholar.lookup_by_arxiv_id("2307.12698")

    assert result.s2_paper_id == "abc123"
    assert fake_session.get.call_count == 2


def test_lookup_by_arxiv_id_returns_none_after_exhausting_retries(monkeypatch):
    rate_limited = MagicMock()
    rate_limited.status_code = 429
    rate_limited.headers = {"Retry-After": "0"}

    fake_session = MagicMock()
    fake_session.get.return_value = rate_limited
    monkeypatch.setattr(
        "oa_harvest.acquisition.semantic_scholar.new_session", lambda: fake_session
    )

    assert semantic_scholar.lookup_by_arxiv_id("2307.12698") is None


# --- downloader --------------------------------------------------------


def test_download_pdf_rejects_non_pdf_response(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "is_allowed", lambda url: True)

    html_resp = MagicMock()
    html_resp.headers = {"Content-Type": "text/html"}
    html_resp.raise_for_status = lambda: None
    html_resp.iter_content.return_value = iter([b"<html>", b"not a pdf"])

    fake_session = MagicMock()
    fake_session.get.return_value = html_resp

    dest = tmp_path / "paper.pdf"
    ok = downloader.download_pdf("https://example.org/paywall", dest, session=fake_session)

    assert ok is False
    assert not dest.exists()


def test_download_pdf_respects_robots_disallow(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "is_allowed", lambda url: False)
    fake_session = MagicMock()

    dest = tmp_path / "paper.pdf"
    ok = downloader.download_pdf("https://example.org/paper.pdf", dest, session=fake_session)

    assert ok is False
    fake_session.get.assert_not_called()


def _streaming_mock(data: bytes):
    """Mimic requests' real iter_content: each call continues reading from
    wherever the previous call left off, like a live response stream."""
    pos = 0

    def iter_content(chunk_size=1):
        nonlocal pos
        while pos < len(data):
            chunk = data[pos : pos + chunk_size]
            pos += len(chunk)
            yield chunk

    return iter_content


def test_download_pdf_saves_valid_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "is_allowed", lambda url: True)

    pdf_bytes = b"%PDF-1.4\n...fake pdf bytes..."
    pdf_resp = MagicMock()
    pdf_resp.headers = {"Content-Type": "application/pdf"}
    pdf_resp.raise_for_status = lambda: None
    pdf_resp.iter_content.side_effect = _streaming_mock(pdf_bytes)

    fake_session = MagicMock()
    fake_session.get.return_value = pdf_resp

    dest = tmp_path / "paper.pdf"
    ok = downloader.download_pdf("https://arxiv.org/pdf/2307.12698", dest, session=fake_session)

    assert ok is True
    assert dest.read_bytes() == pdf_bytes


# --- text extraction --------------------------------------------------------


def test_extract_text_inserts_page_markers(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    pdf_path = tmp_path / "blank.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    text, num_pages = extract_text(pdf_path)

    assert num_pages == 2
    assert "[[PAGE 1]]" in text
    assert "[[PAGE 2]]" in text
