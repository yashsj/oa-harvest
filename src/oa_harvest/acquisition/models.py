from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class PaperMetadata:
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    year: Optional[int]
    venue: Optional[str]
    categories: list[str] = field(default_factory=list)

    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    s2_paper_id: Optional[str] = None
    citation_count: Optional[int] = None

    source_pdf_url: Optional[str] = None
    pdf_source: Optional[str] = None  # "arxiv" | "semantic_scholar" | "selenium_fallback"
    landing_page_url: Optional[str] = None

    pdf_path: Optional[str] = None
    text_path: Optional[str] = None
    num_pages: Optional[int] = None

    query: Optional[str] = None
    fetched_at: Optional[str] = None
    status: str = "pending"  # pending | ok | no_pdf | download_failed | extract_failed
    error: Optional[str] = None

    def to_json_dict(self) -> dict:
        return asdict(self)
