import aiohttp
import logging
import re


async def get_himalayas_jobs(session: aiohttp.ClientSession):
    """Fetches Himalayas jobs from RSS using the shared session."""
    url = "https://himalayas.app/jobs/rss"
    try:
        async with session.get(
            url, timeout=aiohttp.ClientTimeout(total=20)
        ) as response:
            if response.status == 404:
                logging.error(f"Himalayas status {response.status}")
                return None
            if response.status != 200:
                logging.error(f"Himalayas status {response.status}")
                return []
            text = await response.text()

            # Use regex to extract items - much more robust for messy RSS
            items = re.findall(r"<item>(.*?)</item>", text, re.DOTALL)

            jobs = []
            for item_content in items:
                title_match = re.search(
                    r"<title>(.*?)</title>", item_content, re.DOTALL
                )
                link_match = re.search(r"<link>(.*?)</link>", item_content, re.DOTALL)
                # STRICT: Only use <content:encoded> for full JD
                full_desc_match = re.search(
                    r"<content:encoded>(.*?)</content:encoded>", item_content, re.DOTALL
                )
                date_match = re.search(
                    r"<pubDate>(.*?)</pubDate>", item_content, re.DOTALL
                )

                title = title_match.group(1).strip() if title_match else "No Title"
                link = link_match.group(1).strip() if link_match else ""
                desc = full_desc_match.group(1).strip() if full_desc_match else ""
                pubDate = date_match.group(1).strip() if date_match else ""

                company_match = re.search(
                    r"<himalayasJobs:companyName>(.*?)</himalayasJobs:companyName>",
                    item_content,
                    re.DOTALL,
                )
                company = (
                    company_match.group(1).strip() if company_match else "Himalayas"
                )

                # Unwrap CDATA if present
                for tag in ["<![CDATA[", "]]>"]:
                    title = title.replace(tag, "")
                    link = link.replace(tag, "")
                    desc = desc.replace(tag, "")
                    company = company.replace(tag, "")

                job_info = {
                    "id": f"himalayas_{link.strip('/').split('/')[-1]}",
                    "title": title.split(" | ")[0] if " | " in title else title,
                    "company": company,
                    "url": link,
                    "description": desc,
                    "date": pubDate,
                }
                jobs.append(job_info)

            logging.info(
                f"Fetched {len(jobs)} jobs from Himalayas RSS (Full Content Mode)"
            )
            return jobs
    except Exception as e:
        logging.error(f"Error fetching Himalayas: {e}")
        return []
