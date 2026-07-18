"""
main.py — CVPilot Pipeline (FastAPI server + CLI runner).

Pipeline stages:
  1. parse_cv    — Extract structured profile from CV (Gemini 3.1 Flash Lite)
  2. fetch_jobs  — Scrape 8 job sources in parallel (shared aiohttp session)
  3. clean_jobs  — Normalise, deduplicate, filter stale/non-English
  4. filter_embed — Rank jobs via Hugging Face MiniLM sentence similarity
  5. filter_deep  — Gemini deep analysis on top N
"""
import asyncio
import hashlib
import json
import os
import time
import traceback
import warnings
from html import escape
from urllib.parse import urlparse, quote
from contextlib import asynccontextmanager

# Silence common startup warnings
warnings.filterwarnings("ignore", category=UserWarning)

import uvicorn
import aiohttp
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pipeline import clean_jobs, fetch_jobs, filter_deep, filter_embed, parse_cv, interview
from utils.config import (
    DEEP_SCORE_THRESHOLD, EMBED_TOP_N, JOBS_CACHE_TTL,
    OUTPUTS_DIR, STATIC_DIR, TEMPLATES_DIR,
)
from utils.helpers import atomic_write_json, get_score_class, extract_cv_text, extract_json, is_recent, TECH_PATTERNS, SKILL_SYNONYMS
from utils.llm import ai_request, QUESTION_BANK_MODEL, JD_ANALYSIS_MODEL, CV_OPTIMIZE_MODEL
from utils.prompts import CV_FULL_ANALYSIS_PROMPT, format_cv_optimize, format_jd_analysis, format_question_bank
from utils import audio


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Verify lxml is available — BeautifulSoup silently falls back to html.parser
    # which is 3-5x slower for large JD blobs. Fail fast rather than silently degrade.
    try:
        import lxml  # noqa: F401
    except ImportError:
        import warnings
        warnings.warn(
            "[!] lxml is not installed — BeautifulSoup will fall back to the slower "
            "html.parser. Install it: pip install lxml>=5.0.0",
            RuntimeWarning,
            stacklevel=2,
        )
    # This only creates an HTTP session; the HF model runs remotely.  Calling it
    # synchronously keeps configuration warnings visible and avoids an unhandled
    # exception when HF_TOKEN has not yet been configured.
    filter_embed.preload_model()
    yield

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="CVPilot Pipeline", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# ── In-memory session state ────────────────────────────────────────────────────
# Stores the most recent pipeline result so /optimize-cv can access job data
# without re-reading files.
app.state.latest: dict        = {}
app.state.interviews: dict     = {}   # job_id -> interview session dict
app.state.gap_cache: dict      = {}   # {"version": tuple[float, float], "data": dict} for /gap-analysis
app.state.voice_samples: dict  = {}   # voice -> bytes (in-memory cache for /interview/sample)
app.state.question_bank: dict  = {}   # job_id -> question bank result (Feature 5)
MAX_CV_UPLOAD_BYTES = 5 * 1024 * 1024
PIPELINE_RESULT_CACHE_SCHEMA = "post-enrichment-freshness-v2"
PIPELINE_RESULT_CACHE_LIMIT = 5
JD_ANALYSIS_CACHE_SCHEMA = "single-jd-analysis"
JD_ANALYSIS_CACHE_LIMIT = 50
_pipeline_cache_locks: dict[str, asyncio.Lock] = {}
_pipeline_cache_file_lock = asyncio.Lock()
_jd_analysis_locks: dict[str, asyncio.Lock] = {}
_jd_analysis_cache_file_lock = asyncio.Lock()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _is_safe_url(url: str) -> bool:
    try:
        p = urlparse(url)
        return p.scheme in {"http", "https"} and bool(p.netloc)
    except Exception:
        return False


def _resolve_voice(voice: str) -> str:
    """Returns the edge-tts voice string for the given voice key, falling back to default."""
    return audio.VOICES.get(voice.lower(), audio.DEFAULT_VOICE)


def _upload_is_too_large(cv: UploadFile) -> bool:
    """Enforce the same upload cap server-side as the browser UI."""
    return bool(cv.size is not None and cv.size > MAX_CV_UPLOAD_BYTES)


async def _get_or_parse_cv_profile(cv_text: str) -> tuple[dict, str]:
    """Return the hash-matched CV profile, parsing it only when necessary."""
    cv_hash = hashlib.sha256((cv_text + CV_FULL_ANALYSIS_PROMPT).encode()).hexdigest()[:16]
    cache_path = OUTPUTS_DIR / "cv_profile.json"
    try:
        with open(cache_path, encoding="utf-8") as file:
            cached = json.load(file)
        if cached.get("_cv_hash") == cv_hash and cached.get("matcher_profile"):
            return cached, cv_hash
    except (OSError, json.JSONDecodeError, TypeError):
        pass

    cv_data = await asyncio.to_thread(parse_cv.summarize_cv, cv_text)
    if not cv_data.get("matcher_profile"):
        raise RuntimeError("The CV could not be analyzed. Check the API configuration and try again.")
    cv_data["_cv_hash"] = cv_hash
    atomic_write_json(cache_path, cv_data, indent=2, ensure_ascii=False)
    return cv_data, cv_hash


def _jd_analysis_cache_key(cv_hash: str, job_description: str) -> str:
    normalized_jd = " ".join(job_description.split())
    material = f"{JD_ANALYSIS_CACHE_SCHEMA}|{JD_ANALYSIS_MODEL}|{cv_hash}|{normalized_jd}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


async def _load_jd_analysis_cache(cache_key: str) -> dict | None:
    cache_path = OUTPUTS_DIR / "jd_analysis_cache.json"
    async with _jd_analysis_cache_file_lock:
        try:
            with open(cache_path, encoding="utf-8") as file:
                payload = json.load(file)
            entries = payload.get("entries", {})
            entry = entries.get(cache_key)
            if not isinstance(entry, dict) or not isinstance(entry.get("analysis"), dict):
                return None
            entry["last_accessed"] = time.time()
            atomic_write_json(cache_path, {"entries": entries}, indent=2, ensure_ascii=False)
            return entry["analysis"]
        except (OSError, json.JSONDecodeError, TypeError):
            return None


async def _store_jd_analysis_cache(cache_key: str, analysis: dict) -> None:
    cache_path = OUTPUTS_DIR / "jd_analysis_cache.json"
    async with _jd_analysis_cache_file_lock:
        entries: dict = {}
        try:
            with open(cache_path, encoding="utf-8") as file:
                entries = json.load(file).get("entries", {})
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        now = time.time()
        entries[cache_key] = {
            "created_at": now,
            "last_accessed": now,
            "analysis": analysis,
        }
        newest = sorted(
            entries.items(), key=lambda item: item[1].get("last_accessed", 0), reverse=True
        )[:JD_ANALYSIS_CACHE_LIMIT]
        atomic_write_json(cache_path, {"entries": dict(newest)}, indent=2, ensure_ascii=False)


def _normalize_jd_analysis(raw: dict) -> dict:
    """Validate and bound the model response before it reaches the browser."""
    try:
        score = max(0, min(100, int(raw.get("score", 0))))
    except (TypeError, ValueError):
        score = 0
    verdict = (
        "Strong match" if score >= 85 else
        "Good match" if score >= 70 else
        "Partial match" if score >= 50 else
        "Weak match"
    )

    def text(name: str, default: str, limit: int) -> str:
        value = str(raw.get(name) or default).strip()
        return value[:limit]

    def items(name: str, maximum: int) -> list[str]:
        value = raw.get(name, [])
        if not isinstance(value, list):
            return []
        return [str(item).strip()[:240] for item in value if str(item).strip()][:maximum]

    recommendation = text("recommendation", "Apply", 40)
    if recommendation not in {"Apply", "Probably skip"}:
        recommendation = "Apply" if score >= 50 else "Probably skip"
    recommendation_detail = " ".join(
        str(
            raw.get("recommendation_detail")
            or "Review the requirements and apply if the role matches your priorities."
        ).strip().split()[:50]
    )
    cv_focus = items("cv_focus", 5)
    if cv_focus:
        recommendation_detail = f"{recommendation_detail.rstrip('.')} CV emphasis: {'. '.join(cv_focus)}."
    recommendation_detail = " ".join(recommendation_detail.split()[:50])
    return {
        "job_title": text("job_title", "Unknown role", 120),
        "company": text("company", "Unknown company", 120),
        "score": score,
        "verdict": verdict,
        "role_summary": text("role_summary", "No role summary was returned.", 800),
        "why_match": items("why_match", 5),
        "gaps": items("gaps", 4),
        "recommendation": recommendation,
        "recommendation_detail": recommendation_detail,
    }


def _register_manual_job(analysis: dict, job_description: str, cv_text: str) -> str:
    """Expose a pasted JD to the existing details, interview, and CV actions."""
    identity = f"{hashlib.sha256(cv_text.encode('utf-8')).hexdigest()}|{job_description}"
    job_id = "manual_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    rationale_parts = analysis.get("why_match", [])[:2]
    if analysis.get("gaps"):
        rationale_parts.append(f"Main gap: {analysis['gaps'][0]}")
    job = {
        "id": job_id,
        "title": analysis.get("job_title", "Unknown role"),
        "company": analysis.get("company", "Unknown company"),
        "url": "#",
        "date": "",
        "description": job_description,
        "description_preview": job_description[:500].strip(),
        "ai_match": {
            "job_id": job_id,
            "deep_score": analysis.get("score", 0),
            "rationale": " ".join(rationale_parts) or analysis.get("recommendation_detail", ""),
        },
    }
    latest = app.state.latest if app.state.latest.get("cv_text") == cv_text else {}
    jobs = dict(latest.get("filtered_jobs", {}))
    jobs[job_id] = job
    app.state.latest = {"cv_text": cv_text, "filtered_jobs": jobs}
    return job_id


def _clean_jobs_fingerprint(jobs: list[dict]) -> str:
    """Hash only the cleaned fields that affect ranking and deep matching."""
    snapshot = [
        {
            "id": job.get("id", ""),
            "title": job.get("title", ""),
            "company": job.get("company", ""),
            "url": job.get("url", ""),
            "date": job.get("date", ""),
            "description": job.get("description", ""),
        }
        for job in sorted(jobs, key=lambda item: item.get("id", ""))
    ]
    return hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _pipeline_cache_key(cv_hash: str, selected_sources: list[str], jobs_fingerprint: str) -> str:
    material = {
        "schema": PIPELINE_RESULT_CACHE_SCHEMA,
        "cv_hash": cv_hash,
        "sources": sorted(set(selected_sources)),
        "jobs_fingerprint": jobs_fingerprint,
        "embed_model": filter_embed.MODEL_ID,
        "embed_top_n": EMBED_TOP_N,
        "deep_model": filter_deep.DEEP_MATCH_MODEL,
        "deep_score_threshold": DEEP_SCORE_THRESHOLD,
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _load_recent_clean_jobs(selected_sources: list[str]) -> list[dict] | None:
    """Return the matching clean-job snapshot only while its short TTL is valid.

    This is intentionally a failure fallback, not the normal path: successful
    runs always fetch a live source snapshot before deciding whether the costly
    embedding and LLM stages can be reused.
    """
    cache_path = OUTPUTS_DIR / "clean_jobs.json"
    meta_path = OUTPUTS_DIR / "clean_jobs_meta.json"
    try:
        age = time.time() - cache_path.stat().st_mtime
        if age > JOBS_CACHE_TTL:
            return None
        with open(meta_path, encoding="utf-8") as file:
            meta = json.load(file)
        if set(meta.get("requested_sources", [])) != set(selected_sources):
            return None
        with open(cache_path, encoding="utf-8") as file:
            jobs = json.load(file)
        return jobs if isinstance(jobs, list) else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


async def _load_pipeline_cache_entry(cache_key: str) -> dict | None:
    """Read one bounded cache entry and refresh its LRU access timestamp."""
    cache_path = OUTPUTS_DIR / "pipeline_result_cache.json"
    async with _pipeline_cache_file_lock:
        try:
            with open(cache_path, encoding="utf-8") as file:
                payload = json.load(file)
            entries = payload.get("entries", {})
            entry = entries.get(cache_key)
            if not isinstance(entry, dict):
                return None
            entry["last_accessed"] = time.time()
            atomic_write_json(cache_path, {"entries": entries}, indent=2, ensure_ascii=False)
            return entry
        except (OSError, json.JSONDecodeError, TypeError):
            return None


async def _store_pipeline_cache_entry(cache_key: str, entry: dict) -> None:
    """Persist a result snapshot and retain only the most recently used entries."""
    cache_path = OUTPUTS_DIR / "pipeline_result_cache.json"
    async with _pipeline_cache_file_lock:
        entries: dict = {}
        try:
            with open(cache_path, encoding="utf-8") as file:
                entries = json.load(file).get("entries", {})
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        entries[cache_key] = entry
        newest = sorted(
            entries.items(), key=lambda item: item[1].get("last_accessed", 0), reverse=True
        )[:PIPELINE_RESULT_CACHE_LIMIT]
        atomic_write_json(cache_path, {"entries": dict(newest)}, indent=2, ensure_ascii=False)


async def _score_jobs(
    profile: dict,
    cv_data: dict,
    clean_jobs_data: list[dict],
    report,
) -> tuple[list[dict], list[dict]]:
    """Run the quota-consuming ranking stages for one verified job snapshot."""
    await report("embed", f"Ranking {len(clean_jobs_data)} jobs by semantic similarity",
                 f"Ranking {len(clean_jobs_data)} jobs...", {"total": len(clean_jobs_data)})
    top_jobs = await asyncio.to_thread(
        filter_embed.embed_and_rank,
        profile,
        clean_jobs_data,
        EMBED_TOP_N,
        cv_data.get("visual_insights"),
    )

    await report("embed", f"Ranking top {len(top_jobs)} jobs",
                 f"Ranking top {len(top_jobs)} jobs...", {})
    connector = aiohttp.TCPConnector(limit=30)
    async with aiohttp.ClientSession(
        headers={"User-Agent": "Mozilla/5.0"}, connector=connector
    ) as session:
        top_jobs = await filter_embed.enrich_descriptions(top_jobs, session)

    # Some stub-only sources do not expose a date until their detail page is
    # enriched. Those jobs legitimately pass the early clean-stage check as
    # undated, so enforce freshness again now that the authoritative date is
    # available and before spending any deep-analysis quota.
    enriched_count = len(top_jobs)
    top_jobs = [job for job in top_jobs if is_recent(job.get("date", ""), 30)]
    stale_after_enrichment = enriched_count - len(top_jobs)
    if stale_after_enrichment:
        await report(
            "embed",
            f"Removed {stale_after_enrichment} jobs older than 30 days after date enrichment",
            f"Removed {stale_after_enrichment} stale jobs found during enrichment",
            {"stale_after_enrichment": stale_after_enrichment},
        )
    atomic_write_json(OUTPUTS_DIR / "filtered_jobs.json", top_jobs, indent=2, ensure_ascii=False)

    await report("deep", f"Deep analyzing top {len(top_jobs)} jobs",
                 f"Deep analyzing top {len(top_jobs)} jobs...", {"total": len(top_jobs)})
    final_results, _, _, all_scored = await filter_deep.analyze_jobs(profile, top_jobs)

    dates_by_id = {job.get("id"): job.get("date", "") for job in top_jobs}
    for collection in (all_scored, final_results):
        for job in collection:
            if not job.get("date"):
                job["date"] = dates_by_id.get(job.get("id"), "")

    final_results = final_results[:100]
    retry_threshold = DEEP_SCORE_THRESHOLD
    while len(final_results) < 5 and retry_threshold >= 50:
        retry_threshold -= 5
        await report("deep", f"Widening score threshold to {retry_threshold}+",
                     f"Only {len(final_results)} matches found — widening to score ≥{retry_threshold}...")
        final_results = [
            job for job in all_scored
            if job.get("ai_match", {}).get("deep_score", 0) >= retry_threshold
        ][:100]
    return final_results, all_scored


# ── Core Pipeline ──────────────────────────────────────────────────────────────

async def run_full_pipeline(
    cv_text: str,
    selected_sources: list[str],
    on_progress=None,
) -> list:
    """Orchestrates the 5-stage matching pipeline."""

    # The browser normally enforces this, but the API must remain valid when
    # called directly or with a malformed multipart form.
    selected_sources = list(dict.fromkeys(
        source for source in selected_sources if source in fetch_jobs.SOURCE_FUNCTIONS
    ))
    if not selected_sources:
        raise ValueError("Select at least one supported job source.")

    async def report(stage: str, msg: str, ui_msg: str | None = None, extra: dict | None = None):
        if on_progress:
            await on_progress(stage, ui_msg or msg, extra or {})
        print(f"[{stage.upper()}] {msg}")

    # ── Stage 1: Parse CV (with hash-based cache) ──────────────────────────────
    from utils.prompts import CV_FULL_ANALYSIS_PROMPT
    combined_hash = hashlib.sha256((cv_text + CV_FULL_ANALYSIS_PROMPT).encode()).hexdigest()[:16]
    cache_path = OUTPUTS_DIR / "cv_profile.json"
    cv_data    = None

    if cache_path.exists():
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("_cv_hash") == combined_hash:
                cv_data = cached
        except Exception as e:
            print(f"[!] CV cache error: {e}")

    # ── Stage 2: Fetch Jobs (with TTL cache) ───────────────────────────────────
    clean_jobs_cache = OUTPUTS_DIR / "clean_jobs.json"
    clean_jobs_data: list = []
    snapshot_available = False

    # End-to-end cache: when the CV, selected sources, cleaned-job snapshot,
    # and matching configuration are unchanged, restore scored results before
    # touching the embedding endpoint or either LLM stage.
    # Always fetch the current source snapshot. The result cache below only
    # skips HF and LLM work after this live snapshot has been verified.
    await report("fetch", f"Fetching from {len(selected_sources)} job sources",
                 f"Fetching from {len(selected_sources)} sources...")
    fetch_task = fetch_jobs.fetch_all_parallel(selected_sources)

    if cv_data:
        raw_jobs, _ = await fetch_task
    else:
        cv_task = asyncio.to_thread(parse_cv.summarize_cv, cv_text)
        cv_data, (raw_jobs, _) = await asyncio.gather(cv_task, fetch_task)
        cv_data["_cv_hash"] = combined_hash
        if cv_data.get("matcher_profile"):
            atomic_write_json(cache_path, cv_data, indent=2, ensure_ascii=False)

    profile = cv_data.get("matcher_profile", {})
    if not profile:
        raise RuntimeError(
            "Failed to parse CV profile. "
            "The LLM returned an empty or malformed response — check the server logs for details. "
            "Check the server logs for an unavailable provider or an exhausted local quota budget."
        )

    await report("parse", "Candidate profile generated from CV")

    # ── Stage 3: Clean Jobs ────────────────────────────────────────────────────
    raw_count = len(raw_jobs)
    await report("fetch", f"Fetched {raw_count} raw jobs",
                 f"Fetched {raw_count} raw jobs — cleaning...",
                 {"raw_count": raw_count})
    workers = min(os.cpu_count() or 4, 8)
    clean_jobs_data, stats, _ = await asyncio.to_thread(clean_jobs.clean_jobs, raw_jobs, workers)
    if raw_count:
        atomic_write_json(clean_jobs_cache, clean_jobs_data, indent=2, ensure_ascii=False)
        cached_sources = list({j.get("id", "").split("_")[0] for j in clean_jobs_data if "_" in j.get("id", "")})
        atomic_write_json(
            OUTPUTS_DIR / "clean_jobs_meta.json",
            {"sources": cached_sources, "requested_sources": selected_sources},
            indent=2,
            ensure_ascii=False,
        )
        snapshot_available = True
    else:
        clean_jobs_data = _load_recent_clean_jobs(selected_sources) or []
        snapshot_available = bool(clean_jobs_data)
        if snapshot_available:
            print("[!] Fetch returned 0 jobs; using the matching recent clean-jobs cache.")
        else:
            raise RuntimeError(
                "No jobs could be fetched, and no matching recent job snapshot is available. "
                "Check the selected sources and try again."
            )
    await report(
        "clean",
        f"Retained {len(clean_jobs_data)} unique jobs "
        f"(dropped: {stats['stale']} stale, {stats['duplicate']} dup, {stats['non_english']} non-EN)",
        None,
        {"kept": len(clean_jobs_data), **stats},
    )

    jobs_fingerprint = _clean_jobs_fingerprint(clean_jobs_data)
    result_cache_key = _pipeline_cache_key(combined_hash, selected_sources, jobs_fingerprint)
    if snapshot_available:
        cached_entry = await _load_pipeline_cache_entry(result_cache_key)
        if cached_entry:
            cached_results = [
                job for job in cached_entry.get("final_results", [])
                if is_recent(job.get("date", ""), 30)
            ]
            cached_scored = [
                job for job in cached_entry.get("all_scored", cached_results)
                if is_recent(job.get("date", ""), 30)
            ]
            app.state.latest = {
                "cv_text": cv_text,
                "filtered_jobs": {job["id"]: job for job in cached_scored if job.get("id")},
            }
            await report(
                "cache",
                f"Restored {len(cached_results)} results from matching snapshot",
                "Live jobs are unchanged - no Hugging Face or LLM calls",
                {"cache_hit": True, "count": len(cached_results)},
            )
            return cached_results

    # ── Stage 4: Hugging Face sentence-similarity ranking ──────────────────────
    result_lock = _pipeline_cache_locks.setdefault(result_cache_key, asyncio.Lock())
    async with result_lock:
        # Re-check after waiting: another identical request may have populated it.
        if snapshot_available:
            cached_entry = await _load_pipeline_cache_entry(result_cache_key)
            if cached_entry:
                cached_results = [
                    job for job in cached_entry.get("final_results", [])
                    if is_recent(job.get("date", ""), 30)
                ]
                cached_scored = [
                    job for job in cached_entry.get("all_scored", cached_results)
                    if is_recent(job.get("date", ""), 30)
                ]
                app.state.latest = {
                    "cv_text": cv_text,
                    "filtered_jobs": {job["id"]: job for job in cached_scored if job.get("id")},
                }
                await report("cache", f"Restored {len(cached_results)} results from matching snapshot",
                             "Live jobs are unchanged - no Hugging Face or LLM calls",
                             {"cache_hit": True, "count": len(cached_results)})
                return cached_results

        final_results, all_scored = await _score_jobs(
            profile, cv_data, clean_jobs_data, report
        )
        atomic_write_json(OUTPUTS_DIR / "final_matches.json", final_results, indent=2, ensure_ascii=False)
        if snapshot_available:
            await _store_pipeline_cache_entry(
                result_cache_key,
                {
                    "created_at": time.time(),
                    "last_accessed": time.time(),
                    "final_results": final_results,
                    "all_scored": all_scored,
                },
            )
        app.state.latest = {
            "cv_text": cv_text,
            "filtered_jobs": {job["id"]: job for job in all_scored if job.get("id")},
        }
        await report("result", f"Found {len(final_results)} top matching jobs",
                     f"Found {len(final_results)} top matching jobs")
        return final_results

    # ── Stage 4b: Lazy Description Enrichment ──────────────────────────────────
    # All scrapers return stubs (title/company/url/date). Now that we have the
    # top-N survivors, fetch their descriptions in parallel — much cheaper than
    # fetching for all 1500+ raw jobs upfront.
    # ── Stage 5: LLM Deep Match ────────────────────────────────────────────────
    # ── Smart retry: if results are thin, widen threshold by 5 ────────────────
    # Re-filters the already-scored list in-memory — zero extra LLM calls.
    # ── Persist + Cache ────────────────────────────────────────────────────────
# ── HTML Generation ─────────────────────────────────────────────────────────────

def generate_job_table(final_results: list) -> str:
    """Renders the results table HTML from the Jinja2 partial template."""
    if not final_results:
        return "<div class='alert alert-warning'>No high-scoring matches found. Try reducing strictness or checking your CV.</div>"
    return templates.get_template("partials/job_table.html").render(
        jobs=final_results,
        score_color_fn=get_score_class,
        is_safe_url_fn=_is_safe_url,
        escape_fn=escape,
    )


def generate_cv_summary(cv_data: dict) -> str:
    """Renders the CV summary HTML from the Jinja2 partial template."""
    return templates.get_template("partials/cv_summary.html").render(
        profile=cv_data.get("matcher_profile", {}),
        insights=cv_data.get("visual_insights", {}),
        escape_fn=escape,
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    sources = list(fetch_jobs.SOURCE_FUNCTIONS.keys())
    return templates.TemplateResponse("index.html", {"request": request, "sources": sources})


@app.post("/analyze-stream")
async def analyze_stream(
    request: Request,
    cv: UploadFile = File(...),
    sources: list[str] = Form(default=list(fetch_jobs.SOURCE_FUNCTIONS.keys())),
):
    if _upload_is_too_large(cv):
        return HTMLResponse("CV file is too large. Maximum size is 5 MB.", status_code=413)
    cv_text = await extract_cv_text(cv)
    if cv_text is None:
        return HTMLResponse("Unsupported file format.", status_code=400)

    async def event_generator():
        queue = asyncio.Queue()

        async def progress_callback(stage, msg, extra=None):
            await queue.put({"type": "progress", "stage": stage, "msg": msg, **(extra or {})})

        pipeline_task = asyncio.create_task(
            run_full_pipeline(cv_text, sources, on_progress=progress_callback)
        )

        async def watch_pipeline():
            try:
                result = await pipeline_task
                html   = generate_job_table(result)
                await queue.put({"type": "done", "html": html, "count": len(result)})
            except Exception as e:
                traceback.print_exc()
                await queue.put({"type": "error", "msg": str(e)})

        watch_task = asyncio.create_task(watch_pipeline())

        try:
            while True:
                item = await queue.get()
                yield f"data: {json.dumps(item)}\n\n"
                if item["type"] in ("done", "error"):
                    break
        finally:
            pipeline_task.cancel()
            watch_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# NOTE: The old @app.post("/analyze") non-streaming route has been removed.
# It was superseded by /analyze-stream; any accidental call would have blocked
# the server for 2+ minutes with no streaming output.


@app.post("/summary")
async def summary_endpoint(cv: UploadFile = File(...)):
    try:
        if _upload_is_too_large(cv):
            return HTMLResponse("CV file is too large. Maximum size is 5 MB.", status_code=413)
        cv_text = await extract_cv_text(cv)
        if cv_text is None:
            return HTMLResponse("Unsupported file format.", status_code=400)

        cv_data, _ = await _get_or_parse_cv_profile(cv_text)
        return HTMLResponse(generate_cv_summary(cv_data))

    except Exception as e:
        traceback.print_exc()
        return HTMLResponse(
            f"<div class='alert alert-danger'><i class='bi bi-exclamation-triangle me-2'></i>Error: {escape(str(e))}</div>",
            status_code=500,
        )


@app.post("/analyze-jd")
async def analyze_jd_endpoint(
    jd: str = Form(...),
    cv: UploadFile = File(...),
):
    """Analyze one pasted JD against the selected CV without running job search."""
    try:
        if _upload_is_too_large(cv):
            return JSONResponse({"error": "CV file is too large. Maximum size is 5 MB."}, status_code=413)
        # Enforce the product limit at the API boundary as well as in the
        # textarea. Trimming before capping allows a full 5,000-character JD
        # to proceed even when the multipart payload contains trailing space.
        job_description = jd.strip()[:5_000].rstrip()
        if len(job_description) < 100:
            return JSONResponse(
                {"error": "Paste a more complete job description (at least 100 characters)."},
                status_code=400,
            )
        cv_text = await extract_cv_text(cv)
        if not cv_text:
            return JSONResponse({"error": "Unsupported or empty CV file."}, status_code=400)
        cv_data, cv_hash = await _get_or_parse_cv_profile(cv_text)
        cache_key = _jd_analysis_cache_key(cv_hash, job_description)

        analysis = await _load_jd_analysis_cache(cache_key)
        cache_hit = analysis is not None
        if analysis is None:
            analysis_lock = _jd_analysis_locks.setdefault(cache_key, asyncio.Lock())
            async with analysis_lock:
                analysis = await _load_jd_analysis_cache(cache_key)
                cache_hit = analysis is not None
                if analysis is None:
                    prompt = format_jd_analysis(
                        cv_data.get("matcher_profile", {}),
                        cv_data.get("visual_insights", {}),
                        job_description,
                    )
                    content = await asyncio.to_thread(
                        ai_request,
                        prompt,
                        {"type": "json_object"},
                        JD_ANALYSIS_MODEL,
                        "You are a rigorous technical recruiter. Return only the requested JSON report.",
                        fallback_model=False,
                        max_output_tokens=1_800,
                    )
                    raw = extract_json(content or "")
                    if not isinstance(raw, dict):
                        return JSONResponse(
                            {"error": "The analysis provider returned an invalid report. Please try again."},
                            status_code=502,
                        )
                    analysis = _normalize_jd_analysis(raw)
                    await _store_jd_analysis_cache(cache_key, analysis)

        job_id = _register_manual_job(analysis, job_description, cv_text)
        return JSONResponse({**analysis, "job_id": job_id, "cached": cache_hit})
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/interview")
async def interview_page(request: Request):
    """Serves the AI Mock Interview page."""
    return templates.TemplateResponse("interview.html", {"request": request})


@app.get("/job-detail/{job_id}")
async def job_detail_endpoint(job_id: str):
    """Returns the full job object for the side drawer — includes full description, not truncated."""
    latest = app.state.latest
    if not latest:
        return JSONResponse({"error": "No pipeline results in memory."}, status_code=404)
    job = latest.get("filtered_jobs", {}).get(job_id)
    if not job:
        return JSONResponse({"error": f"Job {job_id} not found."}, status_code=404)
    return JSONResponse({
        "id":          job.get("id", ""),
        "title":       job.get("title", ""),
        "company":     job.get("company", ""),
        "url":         job.get("url", "#"),
        "date":        job.get("date", ""),
        "description": job.get("description", ""),   # full description, not the 500-char preview
        "ai_match":    job.get("ai_match", {}),
    })


@app.get("/favicon.ico", include_in_schema=False)
async def favicon_endpoint():
    """Serves the favicon from the static directory."""
    return FileResponse(STATIC_DIR / "favicon.ico")


@app.get("/gap-analysis")
async def gap_analysis_endpoint():
    """
    Computes CV skill gap: skills that appear frequently in matched job descriptions
    but are absent from the candidate's CV profile.
    Returns top 15 missing skills with their frequency count.

    S4 optimization: uses TECH_PATTERNS (pre-compiled at module load) instead of
    building re.compile() calls on every request. ~3x faster.
    Caches result in app.state.gap_cache using both the results and CV-profile
    modification times.
    """
    from collections import Counter

    latest = app.state.latest
    if not latest:
        return JSONResponse({"gaps": [], "cv_skills": [], "total_jobs": 0, "message": "No pipeline results in memory."})

    # Load final matches for JD text
    final_path = OUTPUTS_DIR / "final_matches.json"
    cv_path    = OUTPUTS_DIR / "cv_profile.json"

    if not final_path.exists() or not cv_path.exists():
        return JSONResponse({"gaps": [], "cv_skills": [], "total_jobs": 0, "message": "Run the pipeline first."})

    # ── mtime-based cache: skip recomputation if final_matches.json hasn't changed ──────
    try:
        cache_version = (os.path.getmtime(final_path), os.path.getmtime(cv_path))
    except OSError:
        cache_version = (0.0, 0.0)
    cached = app.state.gap_cache
    if cached.get("version") == cache_version and cached.get("data"):
        return JSONResponse(cached["data"])

    try:
        with open(final_path, encoding="utf-8") as f:
            matches = json.load(f)
        with open(cv_path, encoding="utf-8") as f:
            cv_data = json.load(f)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    # Build candidate skill set (normalized for case-insensitive comparison)
    core_stack = cv_data.get("matcher_profile", {}).get("core_stack", [])
    # Pre-normalize candidate stack to avoid redundant string formatting (P1)
    normalized_stack = [
        s.lower().replace(".", "").replace("-", "").replace(" ", "").strip()
        for s in core_stack
    ]

    # S4: use pre-compiled TECH_PATTERNS (built once at module load via skill_tokens.py)
    # Previously: 30+ re.compile() calls on EVERY request inside the hot path.
    job_texts = [
        " ".join((
            job.get("description", ""),
            job.get("description_preview", ""),
            job.get("ai_match", {}).get("rationale", ""),
        )).lower()
        for job in matches
    ]
    skill_counter: Counter = Counter()
    for text in job_texts:
        for skill, pattern in TECH_PATTERNS:
            if pattern.search(text):
                skill_counter[skill] += 1

    # Filter out skills the candidate already has (using SKILL_SYNONYMS from skill_tokens.py)
    gaps = []
    for skill, count in skill_counter.most_common(30):
        skill_norm = skill.lower().replace(".", "").replace("-", "").replace(" ", "").strip()
        has_skill = False
        for s_norm in normalized_stack:
            if skill_norm == s_norm:
                has_skill = True; break
            if SKILL_SYNONYMS.get(skill_norm) == s_norm or SKILL_SYNONYMS.get(s_norm) == skill_norm:
                has_skill = True; break
            if len(skill_norm) >= 3 and len(s_norm) >= 3 and (skill_norm in s_norm or s_norm in skill_norm):
                has_skill = True; break
        if not has_skill:
            gaps.append({"skill": skill, "count": count,
                         "pct": round(count / max(len(matches), 1) * 100)})
    gaps = gaps[:15]

    cv_skill_freq = []
    for skill, pattern in TECH_PATTERNS:
        # Only count skills present in candidate's core stack
        skill_norm = skill.lower().replace(".", "").replace("-", "").replace(" ", "").strip()
        if not any(skill_norm in s_norm or s_norm in skill_norm for s_norm in normalized_stack):
            continue
        count = sum(1 for text in job_texts if pattern.search(text))
        cv_skill_freq.append({"skill": skill, "count": count,
                               "pct": round(count / max(len(matches), 1) * 100)})

    result_data = {
        "gaps": gaps,
        "cv_skills": cv_skill_freq,
        "total_jobs": len(matches),
    }
    # Store in cache keyed by mtime so next request is instant
    app.state.gap_cache = {"version": cache_version, "data": result_data}
    return JSONResponse(result_data)


# ── AI Mock Interview Routes ───────────────────────────────────────────────────

CV_PROFILE_FILE = OUTPUTS_DIR / "cv_profile.json"
_QUESTION_TYPES = ("behavioral", "technical", "situational", "culture", "role_specific")


def _fallback_question_bank(job: dict) -> list[dict]:
    """Provide a usable Prep bank if the provider returns no valid JSON."""
    role = job.get("title") or "this role"
    company = job.get("company") or "the company"
    prompts = {
        "behavioral": [
            f"Tell me about a time you delivered a difficult outcome relevant to {role}.",
            f"Describe a setback in a role like {role} and how you recovered.",
        ],
        "technical": [
            f"How would you approach the most important technical challenge in this {role} position?",
            f"Which technical trade-off would you expect to make as a {role}, and why?",
        ],
        "situational": [
            f"What would you do in your first week if a critical {role} deliverable was at risk?",
            f"How would you prioritize competing stakeholder requests at {company}?",
        ],
        "culture": [
            f"How do you build alignment with teammates and stakeholders at {company}?",
            "What work environment helps you do your best collaborative work?",
        ],
        "role_specific": [
            f"What part of your background makes you especially effective for this {role} role?",
            f"What would success in this {role} role look like after six months?",
        ],
    }
    return [
        {"type": question_type, "question": question, "hint": "Use a specific example and quantify the outcome where possible."}
        for question_type in _QUESTION_TYPES
        for question in prompts[question_type]
    ]


async def _get_question_bank(job_id: str, job: dict, profile: dict) -> dict:
    """Return one cached, validated prep-question bank for a job."""
    cached = app.state.question_bank.get(job_id)
    if cached and len(cached.get("questions", [])) >= len(_QUESTION_TYPES):
        return cached

    prompt = format_question_bank(profile, job)
    content = await asyncio.to_thread(
        ai_request,
        prompt,
        {"type": "json_object"},
        QUESTION_BANK_MODEL,
        "You are a senior technical interviewer. Generate realistic, role-specific questions.",
        max_output_tokens=2_500,
    )
    from utils.helpers import extract_json
    data = extract_json(content or "") or {"questions": []}
    if not isinstance(data, dict):
        data = {"questions": []}

    questions = [
        {
            "type": str(q.get("type", "behavioral")).strip().lower().replace("-", "_").replace(" ", "_"),
            "question": q.get("question", ""),
            "hint": q.get("hint", ""),
            "practiced": False,
        }
        for q in data.get("questions", [])
        if (
            isinstance(q, dict)
            and q.get("question")
            and str(q.get("type", "behavioral")).strip().lower().replace("-", "_").replace(" ", "_") in _QUESTION_TYPES
        )
    ]
    if len(questions) < len(_QUESTION_TYPES):
        questions = _fallback_question_bank(job)
    result = {"job_id": job_id, "job_title": job.get("title", ""), "questions": questions}
    app.state.question_bank[job_id] = result
    return result


@app.post("/interview/start/{job_id}")
async def interview_start(job_id: str, voice: str = "jenny"):
    """
    Initializes a new interview session for a job and returns the interviewer's
    opening question as streaming MP3 audio.
    Falls back to reading from outputs/filtered_jobs.json if in-memory state
    is stale (e.g. after a server restart).
    """
    # Try in-memory first (fastest), then fall back to disk cache
    job = app.state.latest.get("filtered_jobs", {}).get(job_id)

    if not job:
        filtered_path = OUTPUTS_DIR / "filtered_jobs.json"
        if filtered_path.exists():
            try:
                with open(filtered_path, encoding="utf-8") as f:
                    all_jobs = json.load(f)
                job_map = {j["id"]: j for j in all_jobs if "id" in j}
                job = job_map.get(job_id)
                if job:
                    # Warm the in-memory cache so subsequent routes also find the job
                    if not app.state.latest.get("filtered_jobs"):
                        app.state.latest["filtered_jobs"] = job_map
            except Exception as e:
                print(f"[-] Failed to load filtered_jobs.json: {e}")

    if not job:
        return PlainTextResponse(
            f"Job '{job_id}' not found. Run the pipeline first to populate results.",
            status_code=404,
        )

    profile = {}
    if CV_PROFILE_FILE.exists():
        try:
            with open(CV_PROFILE_FILE, encoding="utf-8") as f:
                profile = json.load(f).get("matcher_profile", {})
        except Exception:
            pass

    question_bank = await _get_question_bank(job_id, job, profile)
    session = await asyncio.to_thread(
        interview.start_interview,
        profile,
        job,
        question_bank.get("questions", []),
    )
    app.state.interviews[job_id] = session

    opening_text  = session["history"][-1]["content"]
    selected_voice = _resolve_voice(voice)

    async def audio_stream():
        async for chunk in audio.stream_audio_chunks(opening_text, selected_voice):
            yield chunk

    return StreamingResponse(
        audio_stream(),
        media_type="audio/mpeg",
        headers={
            "X-Interview-Text": quote(opening_text[:500]),
            "X-Turn": "0",
        },
    )


@app.get("/interview/sample")
async def interview_sample(voice: str = "jenny"):
    """
    Returns a brief TTS audio sample for the selected voice.
    Caches the generated MP3 bytes in app.state.voice_samples so repeated
    "Play sample" clicks never regenerate the same audio — first call only.
    """
    sample_texts = {
        "jenny": "Hello! I am Jenny, your AI recruiter. I'm looking forward to our mock interview.",
        "emma": "Hi! I am Emma. I'll help you prepare for your upcoming role with realistic questions.",
        "andrew": "Hello there! I am Andrew, and I'll be asking you a few technical and behavioral questions.",
        "christopher": "Hello. I am Christopher. Let's work together to polish your interview skills."
    }
    voice_key      = voice.lower()
    text           = sample_texts.get(voice_key, "Hello! This is a voice sample.")
    selected_voice = _resolve_voice(voice_key)

    # Serve from in-memory cache if already generated
    cached_bytes = app.state.voice_samples.get(voice_key)
    if cached_bytes:
        from fastapi.responses import Response
        return Response(content=cached_bytes, media_type="audio/mpeg")

    # Generate and cache on first call
    audio_bytes = await asyncio.to_thread(audio.synthesize_bytes, text, selected_voice)
    app.state.voice_samples[voice_key] = audio_bytes
    from fastapi.responses import Response
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.post("/interview/answer/{job_id}")
async def interview_answer(
    job_id: str,
    recording: UploadFile = File(...),
    voice: str = Form(default="jenny"),
):
    """
    Receives candidate's audio answer, transcribes it via Groq Whisper,
    generates the interviewer's next question via LLM, and streams the
    response back as MP3 audio.
    """
    session = app.state.interviews.get(job_id)
    if session is None:
        return PlainTextResponse("No active interview session.", status_code=400)

    audio_bytes = await recording.read()
    candidate_text, is_silent = await asyncio.to_thread(
        audio.transcribe, audio_bytes, recording.filename or "answer.webm"
    )

    # Graceful silence handling — ask to repeat instead of crashing
    if is_silent:
        sorry_text     = "Sorry, I didn't quite catch that — could you please repeat your answer?"
        selected_voice = _resolve_voice(voice)

        async def sorry_stream():
            async for chunk in audio.stream_audio_chunks(sorry_text, selected_voice):
                yield chunk

        return StreamingResponse(
            sorry_stream(),
            media_type="audio/mpeg",
            headers={
                "X-Interview-Text": quote(sorry_text),
                "X-Candidate-Text": "",
                "X-Silent": "true",
            },
        )

    reply_text     = await asyncio.to_thread(interview.next_turn, session, candidate_text)
    selected_voice = _resolve_voice(voice)

    async def audio_stream():
        async for chunk in audio.stream_audio_chunks(reply_text, selected_voice):
            yield chunk

    return StreamingResponse(
        audio_stream(),
        media_type="audio/mpeg",
        headers={
            "X-Interview-Text": quote(reply_text[:500]),
            # Keep the full practical answer visible; the session already
            # retains the untruncated transcript for scoring and feedback.
            "X-Candidate-Text": quote((candidate_text or "")[:2000]),
            "X-Turn": str(session["turn"]),
        },
    )


@app.post("/interview/finish/{job_id}")
async def interview_finish(job_id: str):
    session = app.state.interviews.get(job_id)
    if not session:
        return PlainTextResponse("No session to finish.", status_code=400)
    try:
        feedback = await asyncio.wait_for(
            asyncio.to_thread(interview.generate_feedback, session),
            timeout=120.0
        )
    except asyncio.TimeoutError:
        return JSONResponse({"error": "Feedback generation timed out. Please try again."}, status_code=504)
    app.state.interviews.pop(job_id, None)
    return JSONResponse(feedback)


@app.get("/interview/voices")
async def interview_voices():
    """Returns the list of available TTS voice options."""
    return JSONResponse({k: v for k, v in audio.VOICES.items()})


@app.get("/interview/questions/{job_id}")
async def interview_questions(job_id: str):
    """
    Feature 5 — Smart Question Bank.
    Returns 10 AI-predicted role-specific interview questions for a given job.
    Results are cached in app.state.question_bank[job_id] so repeated calls
    for the same job never re-invoke the LLM.
    """
    # Look up job from in-memory session or disk cache
    job = app.state.latest.get("filtered_jobs", {}).get(job_id)
    if not job:
        final_path = OUTPUTS_DIR / "filtered_jobs.json"
        if final_path.exists():
            try:
                with open(final_path, encoding="utf-8") as f:
                    job = {j["id"]: j for j in json.load(f)}.get(job_id)
            except Exception:
                pass
    if not job:
        return JSONResponse({"error": f"Job '{job_id}' not found. Run pipeline first."}, status_code=404)

    # Load candidate profile
    profile: dict = {}
    cv_path = OUTPUTS_DIR / "cv_profile.json"
    if cv_path.exists():
        try:
            with open(cv_path, encoding="utf-8") as f:
                profile = json.load(f).get("matcher_profile", {})
        except Exception:
            pass

    return JSONResponse(await _get_question_bank(job_id, job, profile))


@app.post("/optimize-cv")
async def optimize_cv_endpoint(request: Request):
    """Generates an AI-tailored CV for a specific job. Reads from in-memory session state."""
    try:
        body   = await request.json()
        job_id = body.get("job_id")
        if not job_id:
            return PlainTextResponse("Missing job_id", status_code=400)

        latest = app.state.latest
        if not latest:
            return PlainTextResponse("No pipeline results in memory. Run the pipeline first.", status_code=400)

        cv_text = latest.get("cv_text", "")
        job     = latest.get("filtered_jobs", {}).get(job_id)
        if not job:
            return PlainTextResponse(f"Job {job_id} not found in session.", status_code=404)

        prompt = format_cv_optimize(
            cv_text=cv_text,
            job_title=job.get("title", ""),
            job_company=job.get("company", "N/A"),
            job_description=job.get("description", ""),
        )
        optimized = await asyncio.to_thread(
            ai_request,
            prompt,
            None,
            CV_OPTIMIZE_MODEL,
            "You are a professional CV writer. Rewrite the candidate's CV to be perfectly tailored for the target job while remaining truthful.",
            fallback_model=False,
            max_output_tokens=3_072,
        )
        if not optimized:
            return PlainTextResponse("AI failed to generate optimised CV. Try again.", status_code=500)

        safe_title   = job.get("title", "position").replace(" ", "_")[:30]
        safe_company = job.get("company", "company").replace(" ", "_")[:20]
        filename     = f"CV_{safe_company}_{safe_title}.txt"
        return PlainTextResponse(
            optimized,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "X-Filename": filename},
        )
    except Exception as e:
        traceback.print_exc()
        return PlainTextResponse(f"Error: {e}", status_code=500)


# ── Entry Points ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        async def _cli():
            from utils.config import get_cv_file
            cv_file = get_cv_file()
            if not cv_file.exists():
                print(f"[-] CV not found at {cv_file}")
                return
            cv_text = cv_file.read_text(encoding="utf-8", errors="ignore")
            sources = list(fetch_jobs.SOURCE_FUNCTIONS.keys())
            await run_full_pipeline(cv_text, sources)
            print(f"\n[+] Done. Check {OUTPUTS_DIR / 'final_matches.json'}")
        asyncio.run(_cli())
    else:
        uvicorn.run(app, host="127.0.0.1", port=8000)
