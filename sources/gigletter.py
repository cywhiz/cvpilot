"""sources/gigletter.py — Scraper for The Gig Letter (WordPress REST API)."""

import asyncio
import logging

import aiohttp
from bs4 import BeautifulSoup

_BASE_URL = "https://thegigletter.com/wp-json/wp/v2/job_listing?per_page=100&page="
_MAX_PAGES = 20


async def _fetch_page(session: aiohttp.ClientSession, page: int) -> list[dict]:
    """Fetch one REST page and always release its response connection."""
    async with session.get(
        f"{_BASE_URL}{page}", timeout=aiohttp.ClientTimeout(total=10)
    ) as response:
        if response.status != 200:
            logging.warning(f"[gigletter] Page {page} status {response.status}")
            return []
        data = await response.json()
        return data if isinstance(data, list) else []


async def get_gigletter_jobs(session: aiohttp.ClientSession) -> list:
    """
    Fetches jobs from GigLetter's native WordPress REST API.
    Queries Page 1 first to read the X-WP-TotalPages header, then retrieves
    any remaining pages in parallel to avoid redundant 400 errors and timeouts.
    """
    url = f"{_BASE_URL}1"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
            if response.status != 200:
                logging.error(f"[gigletter] Page 1 status {response.status}")
                return []

            # Read WP pagination headers
            total_pages_header = response.headers.get("X-WP-TotalPages")
            total_pages = int(total_pages_header) if (total_pages_header and total_pages_header.isdigit()) else 1
            total_pages = min(total_pages, _MAX_PAGES)

            page1_data = await response.json()
            jobs = []
            if isinstance(page1_data, list):
                for job_data in page1_data:
                    parsed = _parse_job(job_data)
                    if parsed:
                        jobs.append(parsed)

            if total_pages <= 1:
                logging.info(f"[gigletter] Fetched {len(jobs)} jobs from single page")
                return jobs

            # Fetch remaining pages concurrently
            logging.info(f"[gigletter] Fetching remaining {total_pages - 1} pages in parallel")
            pages = await asyncio.gather(
                *[_fetch_page(session, p) for p in range(2, total_pages + 1)],
                return_exceptions=True,
            )
            for page in pages:
                if isinstance(page, Exception):
                    logging.warning(f"[gigletter] Page fetch failed: {page}")
                    continue
                for job_data in page:
                    parsed = _parse_job(job_data)
                    if parsed:
                        jobs.append(parsed)

            logging.info(f"[gigletter] Fetched {len(jobs)} jobs dynamically across {total_pages} pages")
            return jobs
    except Exception as e:
        logging.error(f"Error fetching GigLetter: {e}")
        return []


def _parse_job(job_data: dict) -> dict | None:
    """Parses a single GigLetter job dict. Returns None if malformed."""
    try:
        raw_html = job_data.get("content", {}).get("rendered", "")
        title_raw = job_data.get("title", {}).get("rendered", "No Title")
        return {
            "id": str(job_data.get("id")),
            "title": BeautifulSoup(title_raw, "html.parser").get_text(strip=True),
            "company": job_data.get("metas", {}).get("_job_employer_name", "Unknown"),
            "url": job_data.get("link", ""),
            "date": job_data.get("date", ""),
            "description": raw_html,
        }
    except (KeyError, TypeError, AttributeError) as e:
        logging.warning(f"[gigletter] Failed to parse job {job_data.get('id')}: {e}")
        return None
