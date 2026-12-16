"""Selenium-based last-resort PDF link discovery.

Used only when neither the arXiv API nor the Semantic Scholar API yields a
direct PDF URL for a paper, but we do have a landing page URL. We load the
landing page in headless Chrome and look for an obvious open-access PDF
link. We never attempt to defeat logins, paywalls, or CAPTCHAs -- if the
page requires any of that, or robots.txt disallows us, we give up and
return None.
"""

from __future__ import annotations

import logging
from typing import Optional

from .http_utils import USER_AGENT, is_allowed

logger = logging.getLogger(__name__)

PAGE_LOAD_TIMEOUT_SECONDS = 20
SCRIPT_TIMEOUT_SECONDS = 20


def find_pdf_link(landing_page_url: str) -> Optional[str]:
    """Return a direct PDF URL found on `landing_page_url`, or None."""
    if not is_allowed(landing_page_url):
        logger.info("robots.txt disallows fetching %s; skipping", landing_page_url)
        return None

    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.common.by import By
    except ImportError:
        logger.warning("selenium is not installed; cannot run PDF-link fallback")
        return None

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument(f"--user-agent={USER_AGENT}")

    driver = None
    try:
        # Selenium Manager (bundled with Selenium 4.6+) resolves the
        # matching chromedriver automatically -- no manual driver path needed.
        driver = webdriver.Chrome(options=options)
        driver.set_page_load_timeout(PAGE_LOAD_TIMEOUT_SECONDS)
        driver.set_script_timeout(SCRIPT_TIMEOUT_SECONDS)
        driver.get(landing_page_url)

        anchors = driver.find_elements(By.TAG_NAME, "a")
        candidates = []
        for a in anchors:
            try:
                href = a.get_attribute("href") or ""
                text = (a.text or "").strip().lower()
            except Exception:
                continue
            if not href:
                continue
            is_pdf_href = href.lower().endswith(".pdf") or "/pdf/" in href.lower()
            looks_oa = any(
                kw in text for kw in ("pdf", "download pdf", "open access", "full text")
            )
            if is_pdf_href or looks_oa:
                candidates.append(href)

        for href in candidates:
            if href.lower().endswith(".pdf") or "/pdf/" in href.lower():
                return href
        return candidates[0] if candidates else None
    except Exception as exc:
        logger.info("Selenium fallback failed for %s: %s", landing_page_url, exc)
        return None
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass
