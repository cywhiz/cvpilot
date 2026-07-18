"""
sources/realwork.py — Scraper for RealWork.

Strategy: Fetch all category-specific RSS feeds plus the main feed in parallel
to extract all available jobs (~294 raw jobs), using a semaphore for concurrency
limiting and a retry loop to prevent network dropouts/Cloudflare throttling.
"""
import asyncio
import logging
import re
import aiohttp

FEEDS = [
    "https://www.realworkfromanywhere.com/rss.xml",
    "https://www.realworkfromanywhere.com/remote-fullstack-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-frontend-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-backend-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-software-developer-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-design-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-devops-and-sysadmin-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-management-and-finance-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-product-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-customer-support-jobs/rss.xml",
    "https://www.realworkfromanywhere.com/remote-sales-and-marketing-jobs/rss.xml",
]


async def _fetch_feed(session: aiohttp.ClientSession, url: str, semaphore: asyncio.Semaphore) -> list:
    """Fetch and parse a single RSS feed with retry logic and concurrency limits."""
    async with semaphore:
        for attempt in range(1, 4):
            try:
                # Use a larger 30s timeout to allow slow next.js dynamic feeds to render
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status == 200:
                        text = await response.text()
                        items = re.findall(r'<item>(.*?)</item>', text, re.DOTALL)
                        
                        jobs = []
                        for item_content in items:
                            title_match = re.search(r'<title>(.*?)</title>', item_content, re.DOTALL)
                            link_match  = re.search(r'<link>(.*?)</link>', item_content, re.DOTALL)
                            desc_match  = re.search(r'<description>(.*?)</description>', item_content, re.DOTALL)
                            date_match  = re.search(r'<pubDate>(.*?)</pubDate>', item_content, re.DOTALL)
                            author_match = re.search(r'<author>(.*?)</author>', item_content, re.DOTALL)

                            title   = title_match.group(1).strip() if title_match else "No Title"
                            link    = link_match.group(1).strip()  if link_match  else ""
                            desc    = desc_match.group(1).strip()  if desc_match  else ""
                            pubDate = date_match.group(1).strip()  if date_match  else ""
                            author  = author_match.group(1).strip() if author_match else "Realwork"

                            # Unwrap CDATA/Cleaning
                            title  = title.replace("<![CDATA[", "").replace("]]>", "").strip()
                            link   = link.replace("<![CDATA[", "").replace("]]>", "").strip()
                            desc   = desc.replace("<![CDATA[", "").replace("]]>", "").strip()
                            author = author.replace("<![CDATA[", "").replace("]]>", "").strip()

                            jobs.append({
                                "title":       title,
                                "company":     author,
                                "url":         link,
                                "description": desc,
                                "date":        pubDate,
                            })
                        return jobs
                    
                    elif response.status == 429 or response.status >= 500:
                        if attempt < 3:
                            logging.info(f"[realwork] Status {response.status} for {url} on attempt {attempt}/3 (will retry)")
                        else:
                            logging.warning(f"[realwork] Status {response.status} for {url} on final attempt 3/3")
                    else:
                        logging.warning(f"[realwork] Error fetching feed {url}: Status {response.status}")
                        return []
            except Exception as e:
                if attempt < 3:
                    logging.info(f"[realwork] Exception on attempt {attempt}/3 fetching feed {url}: {e} (will retry)")
                else:
                    logging.warning(f"[realwork] Exception on final attempt 3/3 fetching feed {url}: {e}")
            
            if attempt < 3:
                await asyncio.sleep(0.5 * attempt)
        
        logging.error(f"[realwork] Failed to fetch feed {url} after 3 attempts.")
        return []


async def get_realwork_jobs(session: aiohttp.ClientSession) -> list:
    """
    Fetches jobs from all RealWork RSS feeds in parallel with concurrency throttling.
    Returns all jobs without filtering or deduplication (handled by clean_jobs).
    """
    semaphore = asyncio.Semaphore(3)
    results = await asyncio.gather(*[_fetch_feed(session, u, semaphore) for u in FEEDS])
    all_jobs = []
    for batch in results:
        all_jobs.extend(batch)

    logging.info(f"[realwork] Fetched {len(all_jobs)} raw jobs from {len(FEEDS)} feeds")
    return all_jobs
