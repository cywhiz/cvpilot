"""
sources/enrich.py — Lazy description enrichment for top-N ranked jobs.

Called AFTER embed_and_rank() so we only fetch descriptions for jobs that
actually survived filtering — not for all 1500+ raw candidates.

Extraction strategy (tried in order):
  1. JobPosting JSON-LD  → most reliable, used by Workew, RealWork, Remote100k
  2. CSS selectors       → comprehensive set covering most job boards
  3. og:description meta → short fallback, available on most sites

Fix applied:
  - B1: Previously the outer module-level _SELECTORS list (16 items) was
    completely shadowed by an inner list defined inside _fetch_description()
    (only 6 items). The inner list was the one actually used, causing missed
    JD content. Both lists are now merged at module level and used correctly.
"""
import asyncio
import json
import logging

import aiohttp
from bs4 import BeautifulSoup

from pipeline.clean_jobs import clean_description
from utils.helpers import normalize_date

_CONCURRENCY = 20

# Comprehensive CSS selectors for job description extraction.
# Tried in order. This merged list covers all previously defined selectors.
_SELECTORS = [
    "[itemprop='description']",
    ".job-description",
    ".job_description",
    ".description",
    "div.job-details",
    "div#job-details",
    "div.jobDescription",
    "div#jobDescription",
    ".job-body",
    ".job-post",
    "#job-content",
    ".job-content",
    ".post-content",
    ".entry-content",
    "[data-testid='jobDescriptionText']",
    "article",
    "main",
]


async def _fetch_description(
    session: aiohttp.ClientSession,
    job: dict,
    sem: asyncio.Semaphore,
) -> dict:
    """Fetch a job detail page and populate the description field in-place."""
    if (
        job.get("description")
        and len(job["description"].strip()) > 400
        and job.get("date")
    ):
        return job   # already has a substantial description — skip

    async with sem:
        try:
            async with session.get(
                job["url"],
                timeout=aiohttp.ClientTimeout(total=15),
                allow_redirects=True,
            ) as resp:
                if resp.status != 200:
                    return job
                html = await resp.text()

            soup = BeautifulSoup(html, "lxml")

            # 1. JSON-LD JobPosting
            for script in soup.find_all("script", type="application/ld+json"):
                try:
                    data = json.loads(script.string or "")
                    if isinstance(data, dict):
                        nodes = [data]
                    elif isinstance(data, list):
                        nodes = data
                    else:
                        nodes = []

                    # Handle @graph wrapper
                    for node in nodes:
                        if isinstance(node, dict) and node.get("@graph"):
                            nodes += node["@graph"]

                    for node in nodes:
                        if isinstance(node, dict) and node.get("@type") == "JobPosting":
                            desc = node.get("description", "")
                            date = node.get("datePosted", "")
                            if desc:
                                job["description"] = clean_description(desc)
                            if date and not job.get("date"):
                                job["date"] = normalize_date(date)
                            return job
                except Exception:
                    pass

            # 2. CSS selector fallback — uses the module-level _SELECTORS list
            for sel in _SELECTORS:
                el = soup.select_one(sel)
                if el:
                    # Strip script/style tags from container
                    for s in el(["script", "style", "iframe", "form", "nav", "header", "footer"]):
                        s.decompose()
                    text = el.get_text(separator="\n", strip=True)
                    if len(text) > 200:
                        job["description"] = clean_description(text)
                        return job

            # 3. og:description meta (short fallback)
            og = soup.find("meta", property="og:description")
            if og and og.get("content"):
                job["description"] = clean_description(og["content"])
                return job

        except Exception as e:
            logging.debug(f"[enrich] Failed {job.get('url')}: {type(e).__name__}")

    return job


async def enrich_descriptions(
    jobs: list[dict],
    session: aiohttp.ClientSession,
) -> list[dict]:
    """
    Concurrently fetch descriptions for all jobs that have an empty/short description.
    Skips jobs that already have one (e.g. RemoteOK, Himalayas, Web3Career).

    Args:
        jobs:    Top-N job dicts from embed_and_rank().
        session: Shared aiohttp session (passed in from the caller to reuse
                 existing TCP connections from the fetch stage — S3 optimization).

    Returns:
        Same list with description fields populated where possible.
    """
    needs_enrich = [
        job for job in jobs
        if (
            not job.get("description")
            or len(job.get("description", "").strip()) <= 400
            or not job.get("date")
        )
    ]
    if not needs_enrich:
        logging.info("[enrich] All jobs already have descriptions — skipping.")
        return jobs

    logging.info(f"[enrich] Fetching descriptions for {len(needs_enrich)} jobs...")
    sem = asyncio.Semaphore(_CONCURRENCY)
    await asyncio.gather(
        *[_fetch_description(session, job, sem) for job in needs_enrich],
        return_exceptions=True,
    )
    filled = sum(1 for j in needs_enrich if j.get("description") and len(j["description"]) > 400)
    logging.info(f"[enrich] Enriched {filled}/{len(needs_enrich)} jobs with description.")
    return jobs
