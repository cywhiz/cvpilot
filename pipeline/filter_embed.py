"""
pipeline/filter_embed.py — Stage 4: Semantic ranking via Hugging Face Inference API.

Uses sentence-transformers/all-MiniLM-L6-v2 via HF router (sentence-similarity pipeline):
  - Pure HTTP POST using the already-installed `requests` library
  - Zero local ML dependencies — no PyTorch, no sentence-transformers, no numpy
  - Zero Vercel bundle-size overhead (model runs on HF's always-warm GPU servers)
  - Free forever with a HF read token
  - HF API returns cosine similarity scores directly — no vector math needed locally

Rate limits: HF Serverless Inference has no TPM limit; it only restricts
RPM for very high-volume accounts. For ~600 jobs batched into ~3 requests
per run this is effectively unlimited.
"""

import os
import time

import requests

from utils.config import EMBED_TOP_N, JD_EMBED_CHARS, EMBED_BATCH_SIZE
from sources.enrich import enrich_descriptions  # re-exported for orchestrator use

MODEL_ID  = "sentence-transformers/all-MiniLM-L6-v2"
_HF_URL   = (
    f"https://router.huggingface.co/hf-inference/models"
    f"/{MODEL_ID}/pipeline/sentence-similarity"
)

# Process-level singleton session — created once per server session
_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN is not set. "
                "Get a free read token at https://huggingface.co/settings/tokens "
                "and add it to your .env file."
            )
        _session = requests.Session()
        _session.headers.update({
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {hf_token}",
        })
        print(f"[+] HF Encoder ready (model={MODEL_ID}).")
    return _session


def preload_model() -> None:
    """Initialise the HTTP session when an HF token is configured.

    The remote model itself is loaded on Hugging Face's infrastructure, so a
    local startup pre-warm cannot make it faster.  Skipping this when the token
    is absent avoids an unobserved background-task exception at app startup.
    """
    if not os.getenv("HF_TOKEN"):
        print("[!] HF_TOKEN is not configured; semantic ranking will be unavailable.")
        return
    _get_session()


def _score_batch(
    query: str,
    sentences: list[str],
    session: requests.Session,
) -> list[float]:
    """
    Calls the HF sentence-similarity pipeline for one batch of job texts.

    Args:
        query:     The candidate profile query string (source_sentence).
        sentences: A list of job description strings to score against the query.
        session:   Shared requests.Session with auth header.

    Returns:
        A list of cosine similarity floats, one per input sentence.
    """
    payload = {
        "inputs": {
            "source_sentence": query,
            "sentences":       sentences,
        }
    }

    for attempt, retry_delay in enumerate([5, 10, 30, None]):
        try:
            resp = session.post(_HF_URL, json=payload, timeout=60)

            if resp.status_code == 200:
                scores = resp.json()
                if (
                    not isinstance(scores, list)
                    or len(scores) != len(sentences)
                    or not all(isinstance(score, (int, float)) for score in scores)
                ):
                    raise RuntimeError(f"Unexpected HF similarity response: {scores!r}")
                return [float(score) for score in scores]

            elif resp.status_code == 503:
                # Model waking from cold state on HF servers
                wait = retry_delay if retry_delay is not None else 30
                print(f"[*] HF model loading, retrying in {wait}s (attempt {attempt + 1})...")
                time.sleep(wait)

            elif resp.status_code == 429 and retry_delay is not None:
                print(f"[*] HF rate-limited, retrying in {retry_delay}s (attempt {attempt + 1})...")
                time.sleep(retry_delay)

            else:
                raise RuntimeError(
                    f"HF API error {resp.status_code}: {resp.text[:200]}"
                )

        except requests.RequestException as e:
            if retry_delay is not None:
                print(f"[*] HF request failed ({e}). Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
            else:
                raise

    raise RuntimeError("HF Inference API failed after all retries.")


def _build_query(matcher_profile: dict, visual_insights: dict | None = None) -> str:
    """
    Builds a keyword-dense query paragraph from the CV matcher profile.

    Why keyword-dense rather than a terse single sentence?
    all-MiniLM-L6-v2 was trained on sentence-pair tasks where repeated,
    semantically consistent signals improve embedding quality. A richer
    document with titles, stack, and role keywords repeated in context
    produces a more representative centroid in embedding space than a single
    sentence, leading to measurably better cosine similarity ranking.

    Seniority-prefixed title variants are included (e.g. "Senior Python
    Engineer") to boost similarity against postings that name the seniority
    level explicitly in their title or JD header.

    Includes achievements + top_projects from visual_insights to add domain
    and impact signals otherwise absent from the core skills-only query.
    """
    titles  = matcher_profile.get("ideal_titles", [])
    stack   = matcher_profile.get("core_stack", [])
    level   = matcher_profile.get("seniority", "")
    years   = matcher_profile.get("years_experience", 0)
    stack_str  = ", ".join(stack)
    titles_str = ", ".join(titles)

    seniority_variants = ""
    if level and titles:
        variants = [f"{level} {t}" for t in titles[:3]]
        seniority_variants = " ".join(variants) + ". "

    query = (
        f"Job Seeker Profile: {level} Software Engineer, {years} years of experience. "
        f"Target Roles: {titles_str}. "
        f"{seniority_variants}"
        f"Technical Skills: {stack_str}. "
        f"Keywords: {stack_str}. "
        f"Seeking: {titles_str} position. "
        f"Experience level: {level}."
    )

    # Enrich with achievements and top_projects when available
    insights     = visual_insights or {}
    achievements = insights.get("achievements", [])
    top_projects = insights.get("top_projects", [])
    if achievements:
        query += " Achievements: " + "; ".join(achievements[:3]) + "."
    if top_projects:
        query += " Projects: " + "; ".join(top_projects[:3]) + "."

    return query


def embed_and_rank(
    matcher_profile: dict,
    all_jobs: list,
    top_n: int = EMBED_TOP_N,
    visual_insights: dict | None = None,
) -> list:
    """
    Scores all jobs against the candidate profile via HF sentence-similarity,
    returns top_n ranked by cosine similarity score.

    No local vector cache is needed — the HF API returns raw scores directly
    and is fast enough (~1 second per 250 jobs) for real-time use.

    Args:
        matcher_profile:  Core profile dict (titles, stack, seniority, years).
        all_jobs:         Full list of cleaned jobs.
        top_n:            How many to return.
        visual_insights:  Optional visual_insights from CV parse (achievements,
                          top_projects) used to enrich the query.
    """
    if not all_jobs:
        return []

    session = _get_session()
    query   = _build_query(matcher_profile, visual_insights)

    # Build job text list (title + first JD_EMBED_CHARS chars of description)
    job_texts = [
        f"{j.get('title', '')}. {j.get('description', '')[:JD_EMBED_CHARS]}"
        for j in all_jobs
    ]

    # ── Score all jobs in batches ─────────────────────────────────────────────
    all_scores: list[float] = []
    batch_size = EMBED_BATCH_SIZE
    n_batches  = (len(job_texts) + batch_size - 1) // batch_size
    print(f"[*] HF scoring {len(all_jobs)} jobs in {n_batches} batch(es)...")

    for i in range(0, len(job_texts), batch_size):
        chunk  = job_texts[i : i + batch_size]
        scores = _score_batch(query, chunk, session)
        all_scores.extend(scores)

    # ── Top-N selection (pure Python, no numpy) ───────────────────────────────
    top_n = min(top_n, len(all_jobs))
    # pair each job index with its score, sort descending, take top_n
    ranked = sorted(range(len(all_scores)), key=lambda i: all_scores[i], reverse=True)[:top_n]

    results = []
    for i in ranked:
        job = dict(all_jobs[i])
        job["embed_score"] = round(float(all_scores[i]), 4)
        results.append(job)

    return results
