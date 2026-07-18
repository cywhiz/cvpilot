"""
sources/web3career.py — Scraper for Web3Career XML API.
"""
import os
import logging
import aiohttp
import xml.etree.ElementTree as ET

_BASE_URL = "https://web3.career/api/v1.xml"


async def get_web3career_jobs(session: aiohttp.ClientSession) -> list:
    """
    Fetch and parse jobs from Web3Career XML API feed.
    Returns all 100 raw jobs to the pipeline without early filtering.
    """
    token = os.getenv("WEB3_CAREER_TOKEN")
    if not token:
        logging.error("[web3career] WEB3_CAREER_TOKEN is not configured")
        return []
    url = f"{_BASE_URL}?token={token}&remote=true&limit=100"

    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
            if resp.status != 200:
                logging.error(f"[web3career] status {resp.status}")
                return []
            xml_text = await resp.text()

        root = ET.fromstring(xml_text)
        items = root.findall(".//item")
        
        raw_jobs = []
        for item in items:
            guid = item.find("guid")
            title = item.find("title")
            link = item.find("link")
            desc = item.find("description")
            comp = item.find("company")
            pub_date = item.find("pubDate")

            raw_jobs.append({
                "id":          guid.text.strip() if (guid is not None and guid.text) else "",
                "title":       title.text.strip() if (title is not None and title.text) else "",
                "company":     comp.text.strip() if (comp is not None and comp.text) else "",
                "url":         link.text.strip() if (link is not None and link.text) else "",
                "description": desc.text.strip() if (desc is not None and desc.text) else "",
                "date":        pub_date.text.strip() if (pub_date is not None and pub_date.text) else "",
            })

        logging.info(f"[web3career] Fetched {len(raw_jobs)} raw jobs from XML API")
        return raw_jobs

    except Exception as e:
        logging.error(f"[web3career] Error fetching Web3Career: {e}")
        return []
