import aiohttp


async def get_remoteok_jobs(session: aiohttp.ClientSession):
    url = "https://remoteok.com/api"
    try:
        async with session.get(
            url, timeout=aiohttp.ClientTimeout(total=15)
        ) as response:
            if response.status != 200:
                return []
            jobs = await response.json()

            valid_jobs = []
            for job in jobs:
                if not isinstance(job, dict) or "id" not in job:
                    continue

                valid_jobs.append(
                    {
                        "id": job.get("id"),
                        "title": job.get("position"),
                        "company": job.get("company"),
                        "url": job.get("url"),
                        "description": job.get("description"),
                        "tags": job.get("tags", []),
                        "date": job.get("date"),
                    }
                )

            return valid_jobs
    except Exception:
        return []
