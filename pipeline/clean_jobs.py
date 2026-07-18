"""
pipeline/clean_jobs.py — Cleans, normalises, and deduplicates raw job listings.
"""
import os
import re
import hashlib
from html import unescape
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup, NavigableString

from utils.helpers import normalize_date, is_recent
from utils.config import MAX_JD_CHARS, MAX_JD_WORDS

# ── Regex Patterns ─────────────────────────────────────────────────────────────
_RE_MULTI_SPACE = re.compile(r"[ \t]+")
_RE_URL         = re.compile(r"https?://\S+")
_RE_EMOJI       = re.compile(
    r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0000FE00-\U0000FE0F"
    r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    r"\U00002600-\U000026FF\U00002700-\U000027BF\U0000200D\U00002B50"
    r"\U00002B55\U000023CF\U000023E9-\U000023F3\U000023F8-\U000023FA"
    r"\U0000231A\U0000231B\U00003030\U0000303D\U00002934\U00002935]+"
)
_RE_BULLET = re.compile(r"^[\s]*[•●○◆◇▪▸►▹★✓✔☑✅❌⭐➤→]+\s*", re.MULTILINE)
_BLOCK_TAGS = frozenset([
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br",
    "section", "article", "ul", "ol", "blockquote", "tr", "td",
    "header", "footer", "main", "aside", "pre",
])

# ── Stage 2A: Anchor markers — sections whose content we MUST keep ─────────────
_RE_KEEP_ANCHORS = re.compile(
    r"(?:^|\n)\s*(?:"
    r"requirements?|qualifications?|what you.ll need|what we.re looking for|"
    r"responsibilities|what you.ll do|what you will do|"
    r"must.have|you will|tech stack|core skills|"
    r"experience needed|skills? required|key skills?"
    r")\s*:?\s*(?:\n|$)",
    re.IGNORECASE | re.MULTILINE,
)

# ── Stage 2B: Boilerplate end-markers — cut everything from here onward ────────
# Require a newline + optional whitespace before the keyword so they only fire
# on real section headers, not mid-sentence mentions (e.g. "role benefits from").
_RE_END_MARKERS = re.compile(
    r"(?:^|\n)\s*(?:"
    r"benefits|what we offer|what we provide|perks|"
    r"compensation(?: package)?|salary(?: range)?|"
    r"about (?:the company|us|our company)|our story|who we are|"
    r"equal opportunity|diversity|r[eé]mun[eé]ration|"
    r"interview process|hiring process|next steps|"
    r"apply (?:now|here|today)|how to apply"
    r")\s*:?\s*(?:\n|$)",
    re.IGNORECASE | re.MULTILINE,
)

# ── Stage 3: Board-specific noise patterns — compiled once ────────────────────
_NOISE_PATTERNS = [
    re.compile(r"(?i)please mention the word\s+\S+\s+and tag\s+\S+\s+when applying.*", re.DOTALL),
    re.compile(r"(?i)this is a beta feature to avoid spam applicants.*", re.DOTALL),
    re.compile(r"(?i)companies can search these words to find applicants.*", re.DOTALL),
    re.compile(r"(?i)\(#RM\d+\).*", re.DOTALL),
    re.compile(r"(?i)salary and compensation.*", re.DOTALL),
    re.compile(r"(?i)how to apply.*", re.DOTALL),
    re.compile(r"data:image/[^;]+;base64,[^\s]+"),
    re.compile(r"<[^>]+>"),
    re.compile(r"[^\x09\x0A\x20-\x7E\u00A0-\u00FF\u2010-\u2040]"),
]

# ── Script Detection (non-English) ─────────────────────────────────────────────
_CJK_RE      = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_ARABIC_RE   = re.compile(r"[\u0600-\u06FF]")

# Germanic/Dutch function words that appear in non-English tech job posts.
# These words are distinct enough from English to serve as false-positive
# suppressors without causing false negatives on genuinely English posts.
_NL_DE_RE = re.compile(
    r"\b(und|mit|von|f[uü]r|oder|die|der|das|een|van|voor|zijn|hebben|wordt)\b",
    re.IGNORECASE,
)

_EN_WORDS = {
    "experience", "skills", "join", "must", "can", "not", "new", "all",
    "into", "per", "based", "we", "job", "apply", "company", "requirements",
    "the", "and", "with", "for", "from", "that", "this", "your", "about",
    "will", "have", "you", "are", "our", "team", "role", "work", "is",
    "it", "to", "in", "of", "on", "at",
}

_MOJIBAKE_MAP = {
    "\x82": ",", "\x84": ",,", "\x85": "...", "\x91": "'", "\x92": "'",
    "\x93": '"', "\x94": '"', "\x95": "-", "\x96": "-", "\x97": "-",
    "\x99": "(TM)", "\xa0": " ",
    "\xe2\x80\x99": "'", "\xe2\x80\x9c": '"', "\xe2\x80\x9d": '"',
    "\xe2\x80\x93": "-", "\xe2\x80\x94": "-", "\xe2\x80\xa6": "...",
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def _fix_mojibake(text: str) -> str:
    for k, v in _MOJIBAKE_MAP.items():
        text = text.replace(k, v)
    return text


def _html_to_text(html_str: str) -> str:
    if not html_str:
        return ""
    try:
        # lxml is ~3-5x faster than "html.parser" for large JD blobs.
        soup = BeautifulSoup(html_str, "lxml")
        parts: list[str] = []

        def walk(node):
            if isinstance(node, NavigableString):
                parts.append(str(node))
                return
            is_block = node.name in _BLOCK_TAGS
            if is_block and parts and parts[-1] != "\n":
                parts.append("\n")
            for child in node.children:
                walk(child)
            if is_block:
                parts.append("\n")

        walk(soup)
        return re.sub(r"\n{2,}", "\n\n", "".join(parts).strip())
    except Exception:
        return re.sub(r"<[^>]+>", " ", html_str)


def _extract_jd_meat(html_str: str) -> str:
    """
    Stage 1+2: HTML → plain text, then cut off boilerplate.

    Boundary detection strategy:
      - Find the LAST occurrence of a "keep anchor" (Requirements, Qualifications,
        Responsibilities, etc.). This tells us the minimum position we must keep.
      - Search for the FIRST end-marker (Benefits, About Us, etc.) that appears
        AFTER that keep anchor. Cut the text there.
      - If no keep anchor is found (e.g. very short or unstructured JD), fall back
        to searching for end-markers from 30% in — same as before but now with
        proper word-boundary anchors so mid-sentence salary mentions don't misfire.
      - If the resulting meat is < 150 chars (cut too aggressively), return the
        full text as a safety net.
    """
    if not html_str:
        return ""
    text = _html_to_text(html_str)

    # Find the LAST keep-anchor position — we never cut before this.
    keep_pos = 0
    for m in _RE_KEEP_ANCHORS.finditer(text):
        keep_pos = m.end()   # keep updating; final value = last anchor end

    # If no keep anchor found, default to 30% of doc length as a conservative floor.
    if keep_pos == 0:
        keep_pos = int(len(text) * 0.3)

    # Find the first boilerplate header AFTER the keep boundary.
    end_match = _RE_END_MARKERS.search(text, keep_pos)
    best_end  = end_match.start() if end_match else len(text)

    meat = text[:best_end].strip()
    return meat if len(meat) >= 50 else text.strip()


def clean_description(raw: str) -> str:
    """
    Universal JD normalizer — source-agnostic, no site-specific hacks.

    Strategy: cut at the END, not the beginning.

    Discard headers (Benefits, About Us, How to Apply, Compensation, etc.) are
    highly predictable and consistent across all job boards. Cutting there saves
    40-50% of token volume while keeping everything the LLM needs: the role
    context, responsibilities, and requirements. The short intro paragraph is
    acceptable fluff — the LLM ignores it and it contains <10% of the total tokens.

    Stage 1 — HTML→text  (_html_to_text inside _extract_jd_meat)
      Converts block elements to newlines, preserving section/list structure.

    Stage 2 — Boundary cut  (_extract_jd_meat)
      Pins a floor at the LAST keep-anchor (Requirements, Responsibilities, etc.)
      so a "salary" mention in the opener never triggers an early cut.
      Then finds the FIRST discard header after that floor and cuts there.
      End-markers require a preceding newline so mid-sentence matches never fire.

    Stage 3 — Noise sweep  (_NOISE_PATTERNS + inline passes)
      Removes board spam phrases, URLs, emojis, base64 blobs, residual HTML tags,
      and non-printable characters. Normalises bullets to "- ".
      Collapses horizontal whitespace only — newlines preserved for LLM readability.
    """
    if not raw:
        return ""

    # Stage 1 + 2: HTML → text, then cut boilerplate footer
    text = _extract_jd_meat(raw)
    text = _fix_mojibake(unescape(text))
    text = text.replace("\\n", "\n").replace("\r", "")

    # Stage 3a — strip URLs and emojis
    text = _RE_URL.sub("", text)
    text = _RE_EMOJI.sub("", text)

    # Stage 3b — normalise bullet characters to "- "
    text = _RE_BULLET.sub("- ", text)

    # Stage 3c — board-specific noise (all pre-compiled, single loop)
    for pat in _NOISE_PATTERNS:
        text = pat.sub("", text)

    # Stage 3d — collapse horizontal whitespace; preserve \n for LLM readability
    text = _RE_MULTI_SPACE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)   # max 2 consecutive blank lines
    text = text.strip().replace('"', "").replace("\\", "")

    # Apply the semantic word limit first, then retain a hard character safety cap.
    word_matches = list(re.finditer(r"\S+", text))
    if len(word_matches) > MAX_JD_WORDS:
        text = text[:word_matches[MAX_JD_WORDS - 1].end()].rstrip()
    return text[:MAX_JD_CHARS]


def is_english(text: str) -> bool:
    """
    Library-free English detector using script ratios and functional-word sampling.

    Extended with a Germanic/Dutch false-positive filter: tech job postings in
    Dutch or German often contain enough English tech keywords (python, react,
    aws) and common English function words (and, with, for) to pass the English
    threshold.  The _NL_DE_RE check catches those cases by counting Germanic
    function words that never appear in genuine English text.
    """
    if not text or len(text) < 50:
        return True
    char_count = len(text)
    for pattern in (_CJK_RE, _CYRILLIC_RE, _ARABIC_RE):
        if len(pattern.findall(text)) / char_count > 0.10:
            return False
    if char_count < 100:
        return True
    snippet = f" {text[:1500].lower().replace(chr(10), ' ')} "
    # Germanic/Dutch gate: >5 distinctive function words → not English
    if len(_NL_DE_RE.findall(snippet)) > 5:
        return False
    found_en = sum(1 for w in _EN_WORDS if f" {w} " in snippet)
    threshold = 7 if char_count > 500 else 3
    if found_en >= threshold:
        if len(re.findall(r"Ã¦|Ã¸|Ã¥|Ã¤|Ã¶|Ã¼", text)) > 5:
            return False
        return True
    tech_kw = {"react", "python", "engineer", "developer", "typescript",
                "backend", "frontend", "software", "cloud", "aws", "azure", "devops"}
    if sum(1 for k in tech_kw if k in snippet) >= 1 and found_en >= 3:
        return True
    if len(re.findall(r"[a-zA-Z]", text)) / char_count > 0.8 and found_en >= 4:
        return True
    return False


def _detect_source(url: str) -> str:
    domains = {
        "remoteok.com": "remoteok",
        "weworkremotely.com": "weworkremotely",
        "himalayas.app": "himalayas",
        "realworkfromanywhere.com": "realwork",
        "thegigletter.com": "gigletter",
        "web3.career": "web3career",
        "remote100k.com": "remote100k",
        "workew.com": "workew",
    }
    u = url.lower()
    for domain, name in domains.items():
        if domain in u:
            return name
    return "unknown"


def _normalize_job(data: dict, source_name: str | None = None) -> dict:
    url = data.get("url", "")
    source = source_name or _detect_source(url)
    return {
        "id":          f"{source}_{hashlib.md5(url.encode()).hexdigest()[:8]}",
        "date":        normalize_date(data.get("date", "")),
        "url":         url,
        "company":     data.get("company", "").strip(),
        "title":       data.get("title", "").strip(),
        "description": data.get("description", ""),
    }


def _process_single_job(job: dict) -> tuple[str, dict | None, str | None]:
    """Returns (status, job_or_None, desc_hash_or_None)."""
    url   = job.get("url", "")
    title = job.get("title", "")

    # Apply the first freshness gate after source fetch and normalization.
    # Stub-only sources are checked again after detail-page date enrichment.
    normalized_date = normalize_date(job.get("date", ""))
    if not is_recent(normalized_date, 30):
        return ("stale", None, None)

    if not is_english(title):
        return ("non_english", None, None)

    cleaned = clean_description(job.get("description", ""))

    if len(cleaned) >= 200 and not is_english(cleaned[:1000]):
        return ("non_english", None, None)

    source = _detect_source(url)
    norm   = _normalize_job(job, source)

    clean_title   = unescape(title).replace('"', "").replace("\\", "").replace("\n", " ").strip()
    clean_company = unescape(job.get("company", "")).replace('"', "").replace("\\", "").replace("\n", " ").strip()

    out = {
        **job,
        "id":          norm["id"],
        "date":        norm["date"],
        "description": cleaned,
        "title":       clean_title,
        "company":     clean_company,
    }

    # Strip embedded "at Company" from title when company is already known
    if " at " in out["title"]:
        parts = out["title"].rsplit(" at ", 1)
        cand  = parts[-1].strip()
        co    = out.get("company", "")
        if co and (co.lower() in cand.lower() or cand.lower() in co.lower()):
            out["title"] = parts[0].strip()
        elif not co:
            out["company"] = cand
            out["title"]   = parts[0].strip()

    # Stub-only sources are intentionally enriched after ranking.  Do not treat
    # every empty/short description as the same cross-site repost.
    desc_hash = (
        hashlib.md5(cleaned.encode("utf-16", errors="ignore")).hexdigest()
        if len(cleaned) >= 200 else None
    )
    return ("kept", out, desc_hash)


def clean_jobs(raw_jobs: list, max_workers: int | None = None) -> tuple[list, dict, int]:
    """
    Cleans, normalises, and deduplicates a list of raw job dicts.

    Returns:
        (clean_jobs_list, stats, unique_url_count)
        stats keys: stale, non_english, duplicate, kept
    """
    # 1. Deduplicate by URL first (cheap)
    seen_urls: set[str] = set()
    unique_url_jobs: list[dict] = []
    for job in raw_jobs:
        url = job.get("url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_url_jobs.append(job)

    stats = {"stale": 0, "non_english": 0, "duplicate": 0, "kept": 0}
    clean_list: list[dict] = []
    seen_descs: set[str] = set()

    workers = max_workers or min(os.cpu_count() or 4, 8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for status, job, desc_hash in pool.map(_process_single_job, unique_url_jobs):
            if status == "stale":
                stats["stale"] += 1
            elif status == "non_english":
                stats["non_english"] += 1
            elif status == "kept":
                if desc_hash and desc_hash in seen_descs:  # cross-site repost
                    stats["duplicate"] += 1
                else:
                    if desc_hash:
                        seen_descs.add(desc_hash)
                    clean_list.append(job)
                    stats["kept"] += 1

    return clean_list, stats, len(unique_url_jobs)


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    from utils.config import CLEAN_JOBS_FILE, OUTPUTS_DIR, RAW_JOBS_FILE

    if not RAW_JOBS_FILE.exists():
        print(f"[!] {RAW_JOBS_FILE} not found.")
    else:
        with open(RAW_JOBS_FILE, encoding="utf-8") as f:
            raw = json.load(f)
        result, stats, unique = clean_jobs(raw)
        print(f"[*] {unique} unique URLs -> kept {stats['kept']} "
              f"(dropped: {stats['stale']} stale, {stats['non_english']} non-EN, "
              f"{stats['duplicate']} duplicates)")
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_clean = str(CLEAN_JOBS_FILE) + ".tmp"
        with open(tmp_clean, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        os.replace(tmp_clean, CLEAN_JOBS_FILE)
        print(f"[+] Saved to {CLEAN_JOBS_FILE}")
