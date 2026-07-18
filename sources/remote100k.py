"""
sources/remote100k.py — Scraper for remote100k.com.

Strategy: Parse /sitemap.xml to get all job URLs and extract title/company
from URL slug patterns. Description is intentionally omitted here — it will
be lazily fetched in filter_embed.py AFTER semantic ranking, so we only pay
the HTTP cost for the top-N jobs that survive (not all 1000+).

This reduces initial fetch from ~1000 page requests to 1 sitemap request.
"""
import logging
import re
import xml.etree.ElementTree as ET

import aiohttp

BASE_URL    = "https://remote100k.com"
SITEMAP_URL = f"{BASE_URL}/sitemap.xml"
MAX_JOBS    = 1000


def _slug_to_title_company(url: str) -> tuple[str, str]:
    """
    Best-effort title/company extraction from URL slug.
    e.g. /remote-job/senior-engineer-at-stripe-12345 -> ('Senior Engineer', 'Stripe')
    Falls back to the full slug as title if pattern not matched.
    """
    slug = url.rstrip("/").split("/remote-job/")[-1]
    # Strip trailing numeric ID
    slug = re.sub(r"-\d+$", "", slug)
    # Try " at " pattern
    if "-at-" in slug:
        parts = slug.rsplit("-at-", 1)
        title   = parts[0].replace("-", " ").title()
        company = parts[1].replace("-", " ").title()
        return title, company
    return slug.replace("-", " ").title(), "Remote100k"


async def get_remote100k_jobs(session: aiohttp.ClientSession) -> list:
    """
    Fetches job stubs from remote100k.com via sitemap only.
    Returns lightweight dicts (title, company, url) — descriptions are fetched
    lazily in filter_embed.py after top-N ranking to avoid 1000 page requests.
    """
    try:
        async with session.get(SITEMAP_URL, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                logging.error(f"[remote100k] Sitemap status {resp.status}")
                return []
            xml_text = await resp.text()
    except Exception as e:
        logging.error(f"[remote100k] Sitemap fetch failed: {e}")
        return []

    try:
        root     = ET.fromstring(xml_text)
        ns       = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        all_urls = [loc.text for loc in root.findall(".//sm:loc", ns) if loc.text]
    except ET.ParseError as e:
        logging.error(f"[remote100k] Sitemap parse error: {e}")
        return []

    job_urls = [u for u in all_urls if "/remote-job/" in u][:MAX_JOBS]
    if not job_urls:
        logging.warning("[remote100k] No job URLs in sitemap")
        return []

    jobs = []
    for url in job_urls:
        title, company = _slug_to_title_company(url)
        if title:
            jobs.append({
                "title":       title,
                "company":     company,
                "url":         url,
                "description": "",   # enriched lazily after ranking
                # Sitemap entries do not provide a trustworthy posting date.
                # Keep this unknown until detail-page enrichment finds datePosted.
                "date":        "",
            })

    logging.info(f"[remote100k] {len(jobs)} stubs from sitemap (1 request)")
    return jobs
