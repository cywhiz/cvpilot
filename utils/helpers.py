"""
utils/helpers.py — Shared utilities: dates, JSON, scoring, skill tokens,
and CV extraction.

Consolidated from the former cv_parser.py and skill_tokens.py.
"""
import asyncio
import datetime
import email.utils
import json
import os
import re
import sys
from pathlib import Path

# Prevent CP1252 charmap encoding errors when printing Unicode to standard output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── Date Utilities ────────────────────────────────────────────────────────────

def normalize_date(date_str: str) -> str:
    """
    Standardizes various date formats into ISO 8601 UTC format (YYYY-MM-DD).
    Handles:
    - RFC 2822 (e.g., 'Thu, 05 Mar 2026 10:00:25 GMT')
    - ISO 8601 (e.g., '2026-03-15T06:26:44+00:00', '2025-06-14T00:00:00.000Z')
    - Simple Date strings (e.g., '2026-03-15')
    """
    if not date_str or not isinstance(date_str, str):
        return ""

    date_str = date_str.strip()

    # A date-only value has no timezone. Preserve it exactly instead of
    # treating local midnight as a datetime and shifting it to the previous
    # UTC day in positive-offset timezones.
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', date_str):
        try:
            return datetime.date.fromisoformat(date_str).isoformat()
        except ValueError:
            return ""

    # Try ISO 8601 first (most common in modern APIs)
    try:
        clean_iso = date_str.replace('Z', '+00:00')
        dt = datetime.datetime.fromisoformat(clean_iso)
        if dt.tzinfo is None:
            return dt.date().isoformat()
        return dt.astimezone(datetime.timezone.utc).strftime('%Y-%m-%d')
    except (ValueError, TypeError):
        pass

    # Try RFC 2822 (common in RSS/older headers)
    try:
        dt = email.utils.parsedate_to_datetime(date_str)
        if dt.tzinfo is None:
            return dt.date().isoformat()
        return dt.astimezone(datetime.timezone.utc).strftime('%Y-%m-%d')
    except (ValueError, TypeError, IndexError):
        pass

    # Fallback for plain YYYY-MM-DD or YYYY-MM-DD HH:MM:SS
    if re.match(r'^\d{4}-\d{2}-\d{2}', date_str):
        return date_str[:10]

    return ""


def is_recent(date_val: str, max_days: int = 30) -> bool:
    """
    Checks if a date string is within the last max_days (strictly).

    Returns True for missing/empty dates: several legitimate job sources
    (gigletter, workew) frequently omit date fields entirely — rejecting
    ALL undated jobs would silently drop valid fresh listings from these
    sources. We therefore let undated jobs through and rely on other filters
    (description quality, deduplication) to catch stale content.
    """
    if not date_val:
        return True   # allow undated jobs — source may not publish dates
    norm_iso = normalize_date(date_val)
    if not norm_iso:
        return True   # unparseable date format — give benefit of the doubt
    try:
        dt_val = datetime.date.fromisoformat(norm_iso)
        today = datetime.date.today()
        delta = today - dt_val
        # A future date is malformed source data, not a fresh posting. Keeping
        # it would make it look newer than every genuine listing in the UI.
        return 0 <= delta.days <= max_days
    except Exception:
        return True


# ── Score Classification ─────────────────────────────────────────────────────

def get_score_class(score: int) -> str:
    """
    Returns a CSS class name for a deep-match score.
    Previously _score_color() in main.py — moved here for reuse.
    """
    if score >= 90:
        return "score-high"
    if score >= 80:
        return "score-med"
    return "score-low"


# ── JSON Utilities ────────────────────────────────────────────────────────────

def atomic_write_json(path: Path | str, data, **kwargs) -> None:
    """
    Writes data to a JSON file atomically using a tmp-then-replace pattern.
    Prevents partial/corrupt files if the process crashes mid-write.

    kwargs are forwarded to json.dump (e.g. indent=2, ensure_ascii=False).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, **kwargs)
    os.replace(tmp, path)


def _extract_partial_matches(text: str) -> list:
    """
    Salvages complete match objects from a truncated JSON response.
    Walks the 'matches' array extracting fully-formed {…} objects.
    """
    match_start = text.find('"matches"')
    start_idx = text.find('[', match_start) if match_start != -1 else text.find('[')
    if start_idx == -1:
        return []

    matches, depth, start = [], 0, None
    for i in range(start_idx + 1, len(text)):
        ch = text[i]
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                    if "job_id" in obj:
                        matches.append(obj)
                except Exception:
                    pass
                start = None
        elif ch == ']' and depth == 0:
            break
    return matches


def extract_json(text: str):
    """
    Robustly extracts and parses JSON from a string that may contain
    markdown fences or conversational filler.
    Falls back to partial match extraction for truncated responses.
    """
    if not text:
        return None

    # 1. Strip markdown fences
    md = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if md:
        text = md.group(1)

    text = text.strip()

    # 2. Fast-path: looks like valid JSON
    if text.startswith(("{", "[")):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    # 3. Find the first { or [ and pair it with the last } or ]
    sb, sq = text.find("{"), text.find("[")
    if sb != -1 and (sq == -1 or sb < sq):
        candidate = text[sb: text.rfind("}") + 1]
    elif sq != -1:
        candidate = text[sq: text.rfind("]") + 1]
    else:
        candidate = text

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as jde:
        print(f"[-] JSON parse error: {jde}")

    # 4. Fallback: salvage partial matches array (filter_deep truncation)
    if '"matches"' in text or text.strip().startswith('['):
        partial = _extract_partial_matches(text)
        if partial:
            print(f"[!] JSON truncated — salvaged {len(partial)} match objects.")
            return {"matches": partial}

    print(f"[-] Failed to parse JSON. Preview: {text[:120]}...")
    return None


# ── Text Parsing Utilities (used by interview feedback parser) ────────────────

def extract_section(label: str, text: str) -> str:
    """
    Extracts a named section from structured LLM output (e.g. OVERALL, STRENGTHS).
    Handles optional markdown bold/italic wrappers around labels.
    """
    pattern = rf"(?:\*|_)*{label}(?:\*|_|:|[^\S\r\n])*\n?([\s\S]*?)(?=\n\s*(?:\*|_)*[A-Z_]{{3,}}(?:\*|_|:)*:(?:\*|_)*\s*|$)"
    m = re.search(pattern, text or "")
    return m.group(1).strip() if m else ""


def extract_bullets(label: str, text: str) -> list[str]:
    """
    Extracts bullet-point items from a named section.
    Returns a list of cleaned strings (leading '-', '•', spaces removed).
    """
    block = extract_section(label, text)
    return [b.lstrip("-• ").strip() for b in block.splitlines() if b.strip().startswith(("-", "•"))]


async def extract_cv_text(cv) -> str | None:
    """
    Extracts plain text from an uploaded CV file.
    Supports PDF, TXT, and DOCX formats.
    Returns None for unsupported formats.
    """
    from pipeline import parse_cv

    filename = cv.filename.lower() if cv.filename else ""
    if cv.content_type == "application/pdf" or filename.endswith(".pdf"):
        return await asyncio.to_thread(parse_cv.extract_pdf, cv.file)
    elif cv.content_type == "text/plain" or filename.endswith(".txt"):
        return (await cv.read()).decode("utf-8", errors="ignore")
    elif (
        cv.content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or filename.endswith(".docx")
    ):
        return await asyncio.to_thread(parse_cv.extract_docx, cv.file)
    return None


# ── Skill Token Registry ──────────────────────────────────────────────────────
# (moved from utils/skill_tokens.py)

TECH_TOKENS: list[str] = [
    "python", "javascript", "typescript", "react", "vue", "angular", "node", "nodejs",
    "next.js", "nextjs", "express", "fastapi", "django", "flask", "rails", "laravel",
    "java", "kotlin", "swift", "go", "golang", "rust", "c++", "c#", "php", "ruby",
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
    "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ansible", "ci/cd",
    "graphql", "rest", "grpc", "kafka", "rabbitmq", "celery",
    "machine learning", "deep learning", "llm", "nlp", "pytorch", "tensorflow",
    "scikit-learn", "pandas", "numpy", "spark", "hadoop",
    "git", "github", "linux", "bash", "nginx",
    "solidity", "web3", "blockchain", "ethers.js", "hardhat",
    "tailwind", "figma", "sass", "webpack", "vite",
]

SKILL_SYNONYMS: dict[str, str] = {
    "nextjs":  "next.js",  "next.js":  "nextjs",
    "nodejs":  "node.js",  "node.js":  "nodejs",
    "golang":  "go",       "go":       "golang",
    "reactjs": "react",    "react":    "reactjs",
    "vuejs":   "vue",      "vue":      "vuejs",
}

# Pre-compiled once at import time — not per-request
TECH_PATTERNS: list[tuple[str, re.Pattern]] = [
    (skill, re.compile(r'\b' + re.escape(skill) + r'\b', re.IGNORECASE))
    for skill in TECH_TOKENS
]
