"""
Static-locator (no healing) baseline for the real-browser evaluation.

This is what a traditional Playwright/Selenium script does: use a fixed selector. When
the page is mutated (id changed / text renamed), the selector misses and the step fails.
Used as the comparison point against the RL/heal-based agent in playwright_eval.py.
"""
from __future__ import annotations

from typing import Optional


def find_static(page, selector: str, timeout_ms: int = 1500) -> Optional[object]:
    """Return the element handle for a fixed selector, or None if it no longer matches."""
    try:
        el = page.query_selector(selector)
        return el
    except Exception:
        return None
