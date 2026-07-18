"""
sources/workew.py — Scraper for workew.com.

Phase 1 only: Use the WP Job Manager AJAX endpoint to collect all job stubs
(title, company, url) via 3 POST requests. Description is intentionally left
empty here — it will be lazily fetched in filter_embed.py AFTER semantic
ranking, so we only pay the HTTP cost for the top-N jobs that survive.
"""
import asyncio
import logging

import aiohttp
from bs4 import BeautifulSoup

_AJAX_URL = "https://workew.com/jm-ajax/get_listings/"
_PER_PAGE = 100


def _parse_cards(html: str) -> list[dict]:
    """Extract job stubs from WP Job Manager card HTML."""
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for card in soup.select('li[id^="job_listing-"]'):
        title_el   = card.select_one(".w-job-card__title")
        company_el = card.select_one(".w-job-card__company strong")
        link_el    = card.select_one("a.w-job-card__link")
        title   = title_el.get_text(strip=True)   if title_el   else ""
        company = company_el.get_text(strip=True) if company_el else "Workew"
        url     = link_el.get("href", "")         if link_el    else ""
        if title and url:
            jobs.append({
                "id":          card.get("id", ""),
                "title":       title,
                "company":     company,
                "url":         url,
                "description": "",   # enriched lazily after ranking
                "date":        "",
            })
    return jobs


async def _fetch_ajax_page(session: aiohttp.ClientSession, page: int) -> dict:
    async with session.post(
        _AJAX_URL,
        data={"per_page": str(_PER_PAGE), "page": str(page), "show_pagination": "false"},
        headers={"X-Requested-With": "XMLHttpRequest"},
        timeout=aiohttp.ClientTimeout(total=20),
    ) as resp:
        if resp.status != 200:
            logging.warning(f"[workew] AJAX page={page} status {resp.status}")
            return {}
        return await resp.json(content_type=None)


async def get_workew_jobs(session: aiohttp.ClientSession) -> list:
    """
    Fetches all Workew job stubs via the AJAX listing endpoint (3 POST requests).
    Returns ~266 stub dicts; descriptions are populated later in filter_embed.py.
    """
    try:
        first = await _fetch_ajax_page(session, 1)
    except Exception as e:
        logging.error(f"[workew] AJAX first page failed: {e}")
        return []

    if not first.get("found_jobs"):
        logging.warning("[workew] No jobs found in AJAX response")
        return []

    max_pages = int(first.get("max_num_pages", 1))
    all_html  = [first.get("html", "")]

    if max_pages > 1:
        extra = await asyncio.gather(
            *[_fetch_ajax_page(session, p) for p in range(2, max_pages + 1)],
            return_exceptions=True,
        )
        for r in extra:
            if isinstance(r, dict):
                all_html.append(r.get("html", ""))
            elif isinstance(r, Exception):
                logging.warning(f"[workew] AJAX page error: {r}")

    jobs = []
    for html in all_html:
        jobs.extend(_parse_cards(html))

    logging.info(f"[workew] {len(jobs)} stubs collected ({max_pages} AJAX pages)")
    return jobs
