import aiohttp
import asyncio
import hashlib
import xml.etree.ElementTree as ET
import logging


RSS_FEEDS = [
    "https://weworkremotely.com/remote-jobs.rss",
    "https://weworkremotely.com/categories/remote-customer-support-jobs.rss",
    "https://weworkremotely.com/categories/remote-product-jobs.rss",
    "https://weworkremotely.com/categories/remote-full-stack-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-back-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-front-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-sales-and-marketing-jobs.rss",
    "https://weworkremotely.com/categories/remote-management-and-finance-jobs.rss",
    "https://weworkremotely.com/categories/remote-design-jobs.rss",
    "https://weworkremotely.com/categories/remote-devops-sysadmin-jobs.rss",
    "https://weworkremotely.com/categories/all-other-remote-jobs.rss"
]

async def fetch_one_rss(session: aiohttp.ClientSession, url: str):
    """Fetch and parse a single RSS feed."""
    try:
        async with session.get(url, timeout=15) as response:
            if response.status != 200:
                logging.error(f"WWR RSS Error: {url} status {response.status}")
                return []
            text = await response.text()
            root = ET.fromstring(text)
            
            jobs = []
            for item in root.findall(".//item"):
                title = item.find("title").text if item.find("title") is not None else "No Title"
                link = item.find("link").text if item.find("link") is not None else ""
                desc = item.find("description").text if item.find("description") is not None else ""
                pubDate = item.find("pubDate").text if item.find("pubDate") is not None else ""
                
                # Title is often "Company: Position" in WWR RSS
                display_title = title
                company_name = "WeWorkRemotely"
                if " : " in title:
                    company_name, display_title = [s.strip() for s in title.split(" : ", 1)]
                elif ": " in title:
                    company_name, display_title = [s.strip() for s in title.split(": ", 1)]
                
                # Link is usually unique for WWR
                # ID format: weworkremotely_dk63evqv
                job_id = f"weworkremotely_{link.split('/')[-1]}" if "/" in link else f"weworkremotely_{hashlib.md5(link.encode()).hexdigest()[:8]}"
                
                job_info = {
                    "id": job_id,
                    "company": company_name,
                    "title": display_title,
                    "url": link,
                    "description": desc,
                    "date": pubDate
                }
                jobs.append(job_info)
            return jobs
    except Exception as e:
        logging.error(f"Error fetching WeWorkRemotely RSS: {e}")
        return []

async def get_weworkremotely_jobs(session: aiohttp.ClientSession):
    """
    Scraper for WeWorkRemotely.
    Fetches all subcategory feeds in parallel and deduplicates them by URL.
    """
    tasks = [fetch_one_rss(session, url) for url in RSS_FEEDS]
    results = await asyncio.gather(*tasks)
    
    seen_urls = set()
    unique_jobs = []
    
    for jobs_list in results:
        for job in jobs_list:
            url = job.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_jobs.append(job)
                
    logging.info(f"Fetched {len(unique_jobs)} total unique jobs from WWR (all categories)")
    return unique_jobs
