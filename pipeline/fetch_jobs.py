"""
pipeline/fetch_jobs.py — Parallel fetcher for all configured job sources.
"""
import asyncio
import logging
import random
import time
from typing import Any

import aiohttp

from sources.remoteok       import get_remoteok_jobs
from sources.weworkremotely import get_weworkremotely_jobs
from sources.himalayas      import get_himalayas_jobs
from sources.realwork       import get_realwork_jobs
from sources.remote100k     import get_remote100k_jobs
from sources.gigletter      import get_gigletter_jobs
from sources.web3career     import get_web3career_jobs
from sources.workew         import get_workew_jobs
from pipeline.clean_jobs    import _normalize_job

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Fedora; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0",
]

MAX_RETRIES = 3

SOURCE_FUNCTIONS: dict[str, Any] = {
    "remoteok":       get_remoteok_jobs,
    "weworkremotely": get_weworkremotely_jobs,
    "himalayas":      get_himalayas_jobs,
    "realwork":       get_realwork_jobs,
    "remote100k":     get_remote100k_jobs,
    "gigletter":      get_gigletter_jobs,
    "web3career":     get_web3career_jobs,
    "workew":         get_workew_jobs,
}


def _validate_job(job: dict) -> bool:
    """Minimal schema check — title and url are required."""
    return bool(job.get("title") and job.get("url"))


async def _fetch_source(
    name: str,
    session: aiohttp.ClientSession,
) -> tuple[str, list, str]:
    """
    Fetches one source using the shared session, with bounded retry for
    unexpected exceptions and schema validation. Source adapters already
    handle their own HTTP status/retry policies, so an empty result is
    returned immediately instead of triggering a duplicate outer retry.

    Using a shared session (created once in fetch_all_parallel) allows
    aiohttp to reuse the underlying TCP connection pool across all sources,
    avoiding redundant handshakes for sources that share CDN infrastructure.
    """
    start       = time.perf_counter()

    for attempt in range(MAX_RETRIES):
        try:
            jobs_list = await SOURCE_FUNCTIONS[name](session)
            elapsed = time.perf_counter() - start
            if jobs_list is None:
                return name, [], f"Permanent failure (e.g. status 404) ({elapsed:.2f}s)"
            if not jobs_list:
                return name, [], f"0 jobs ({elapsed:.2f}s; empty or source-reported failure)"

            # S10: Single-pass normalize — build normalized dict once, then validate.
            # Previously called _normalize_job(j) twice per job (once for check, once for list).
            normalized = [
                n for j in jobs_list
                if isinstance(j, dict) and _validate_job(n := _normalize_job(j, name))
            ]
            if not normalized:
                return name, [], "Schema mismatch (no valid jobs)"
            elapsed = time.perf_counter() - start
            return name, normalized, f"{len(normalized)} jobs ({elapsed:.2f}s)"

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(2 ** attempt)
            else:
                elapsed = time.perf_counter() - start
                return name, [], f"Error after {MAX_RETRIES} attempts ({elapsed:.2f}s): {e}"

    elapsed = time.perf_counter() - start
    return name, [], f"Max retries exceeded ({elapsed:.2f}s)"


async def fetch_all_parallel(
    selected_sources: list[str],
    save_to_file: bool = False,
) -> tuple[list, dict]:
    """
    Runs all selected sources in parallel under a single shared aiohttp session
    and returns (all_raw_jobs, reports).

    One UA is chosen for the session (rotation was per-source before; with a
    shared session we pick once). For anti-bot variation across runs the UA
    still rotates on every pipeline execution.
    """
    valid = [n for n in selected_sources if n in SOURCE_FUNCTIONS]
    if not valid:
        return [], {}

    headers = {"User-Agent": random.choice(_USER_AGENTS)}
    # Connector with keep-alive for TCP connection reuse across sources
    connector = aiohttp.TCPConnector(limit=20, limit_per_host=5)

    async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
        results = await asyncio.gather(*[_fetch_source(n, session) for n in valid])

    all_jobs: list[dict] = []
    reports:  dict[str, str] = {}
    for name, jobs, report in results:
        all_jobs.extend(jobs)
        reports[name] = report

    if save_to_file:
        from utils.config import OUTPUTS_DIR, RAW_JOBS_FILE
        from utils.helpers import atomic_write_json
        if all_jobs:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            atomic_write_json(RAW_JOBS_FILE, all_jobs, indent=2, ensure_ascii=False)
            logging.info(f"Raw jobs saved to {RAW_JOBS_FILE}")
        else:
            logging.warning("Fetch returned 0 jobs; preserving the existing raw-jobs cache.")

    return all_jobs, reports


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    start = time.perf_counter()
    jobs, reports = asyncio.run(fetch_all_parallel(list(SOURCE_FUNCTIONS.keys()), save_to_file=True))
    print("\n--- Source Report ---")
    for src, rep in reports.items():
        print(f"  {src:<18}: {rep}")
    print(f"\n[+] {len(jobs)} raw jobs | {time.perf_counter() - start:.2f}s")
