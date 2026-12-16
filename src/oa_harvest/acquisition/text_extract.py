from __future__ import annotations

from pathlib import Path
from typing import Tuple

from pypdf import PdfReader


def extract_text(pdf_path: Path) -> Tuple[str, int]:
    """Extract plain text from a PDF, inserting a "[[PAGE n]]" marker
    (1-indexed) before each page's text so downstream stages can map
    extracted claims back to a specific page.

    Returns (full_text, num_pages).
    """
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)

    parts: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        parts.append(f"[[PAGE {i}]]\n{page_text.strip()}")

    return "\n\n".join(parts), num_pages
