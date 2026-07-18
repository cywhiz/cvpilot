"""
Central configuration for the CVPilot pipeline.
All paths are resolved relative to this file — never relative to cwd.
All pipeline constants live here — no more magic numbers scattered across files.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# ── Project Root ───────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).parent.parent   # d:/projects/cvpilot/
load_dotenv(PROJECT_ROOT / ".env")
IS_VERCEL     = bool(os.getenv("VERCEL"))
OUTPUTS_DIR   = Path("/tmp/cvpilot/outputs") if IS_VERCEL else PROJECT_ROOT / "outputs"
TOOLS_DIR     = PROJECT_ROOT / "tools"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR    = PROJECT_ROOT / "static"

# ── CV Resolution ──────────────────────────────────────────────────────────────
def get_cv_file() -> Path:
    """Returns the CV path, preferring cv.txt at project root over sample."""
    primary = PROJECT_ROOT / "cv.txt"
    return primary if primary.exists() else TOOLS_DIR / "sample_cv.txt"

RAW_JOBS_FILE      = OUTPUTS_DIR / "raw_jobs.json"
CV_PROFILE_FILE    = OUTPUTS_DIR / "cv_profile.json"
CLEAN_JOBS_FILE    = OUTPUTS_DIR / "clean_jobs.json"
FILTERED_JOBS_FILE = OUTPUTS_DIR / "filtered_jobs.json"
FINAL_MATCHES_FILE = OUTPUTS_DIR / "final_matches.json"

# ── Pipeline Tuning ────────────────────────────────────────────────────────────
DEEP_SCORE_THRESHOLD = 75       # Minimum deep match score included in results
EMBED_TOP_N          = 100      # Jobs passed from embedding stage to LLM stage
JOBS_CACHE_TTL       = 15 * 60  # Seconds before clean_jobs cache is stale (15 min)
MAX_JD_WORDS         = 500      # Keep descriptions compact for downstream LLM prompts
MAX_JD_CHARS         = 3_000    # Absolute safety cap after the word limit

# all-MiniLM-L6-v2 truncates at 256 tokens (~1,024–1,200 characters).
# Sending more text does not improve the similarity score.
JD_EMBED_CHARS       = 1_200    # Characters sent to the HF similarity endpoint per job

# A modest request size keeps HF router payloads and retry costs predictable.
EMBED_BATCH_SIZE     = 64
