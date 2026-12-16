from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from . import arxiv_source, semantic_scholar, selenium_fallback
from .downloader import download_pdf
from .http_utils import new_session
from .models import PaperMetadata
from .text_extract import extract_text

logger = logging.getLogger(__name__)


def _sanitize_id(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", raw)


def make_paper_id(arxiv_id: str | None, title: str) -> str:
    if arxiv_id:
        return _sanitize_id(arxiv_id)
    digest = hashlib.sha1(title.strip().lower().encode("utf-8")).hexdigest()[:12]
    return f"paper_{digest}"


def run_pipeline(query: str, max_results: int, out_dir: Path) -> list[PaperMetadata]:
    papers_dir = out_dir / "papers"
    text_dir = out_dir / "text"
    papers_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    session = new_session()
    arxiv_results = arxiv_source.search_arxiv(query, max_results=max_results)
    logger.info("arXiv search returned %d results", len(arxiv_results))

    records: list[PaperMetadata] = []

    with open(metadata_path, "w", encoding="utf-8") as mf:
        for entry in arxiv_results:
            paper_id = make_paper_id(entry.arxiv_id, entry.title)
            record = PaperMetadata(
                paper_id=paper_id,
                title=entry.title,
                authors=entry.authors,
                abstract=entry.abstract,
                year=entry.year,
                venue=None,
                categories=entry.categories,
                arxiv_id=entry.arxiv_id,
                doi=entry.doi,
                landing_page_url=entry.abs_url,
                query=query,
                fetched_at=datetime.now(timezone.utc).isoformat(),
            )

            s2 = None
            if entry.arxiv_id:
                s2 = semantic_scholar.lookup_by_arxiv_id(entry.arxiv_id)
            if s2:
                record.s2_paper_id = s2.s2_paper_id
                record.doi = record.doi or s2.doi
                record.citation_count = s2.citation_count
                record.venue = s2.venue
                record.year = record.year or s2.year

            pdf_url = entry.pdf_url
            pdf_source = "arxiv" if pdf_url else None
            if not pdf_url and s2 and s2.open_access_pdf_url:
                pdf_url = s2.open_access_pdf_url
                pdf_source = "semantic_scholar"
            if not pdf_url and entry.abs_url:
                pdf_url = selenium_fallback.find_pdf_link(entry.abs_url)
                pdf_source = "selenium_fallback" if pdf_url else None

            record.source_pdf_url = pdf_url
            record.pdf_source = pdf_source

            if not pdf_url:
                record.status = "no_pdf"
                _write_record(mf, record)
                records.append(record)
                continue

            pdf_path = papers_dir / f"{paper_id}.pdf"
            ok = download_pdf(pdf_url, pdf_path, session=session)
            if not ok:
                record.status = "download_failed"
                _write_record(mf, record)
                records.append(record)
                continue
            record.pdf_path = str(pdf_path)

            try:
                text, num_pages = extract_text(pdf_path)
            except Exception as exc:
                logger.warning("Text extraction failed for %s: %s", paper_id, exc)
                record.status = "extract_failed"
                record.error = str(exc)
                _write_record(mf, record)
                records.append(record)
                continue

            text_path = text_dir / f"{paper_id}.txt"
            text_path.write_text(text, encoding="utf-8")
            record.text_path = str(text_path)
            record.num_pages = num_pages
            record.status = "ok"

            _write_record(mf, record)
            records.append(record)

    return records


def _write_record(fh, record: PaperMetadata) -> None:
    fh.write(json.dumps(record.to_json_dict(), ensure_ascii=False) + "\n")
    fh.flush()
