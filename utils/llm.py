"""Shared Gemini and Groq client with proactive quota reservation.

Routing is deliberately task-specific:
  * Gemini 3.1 Flash Lite handles every recurring/high-volume workload.
  * Groq GPT-OSS 120B is reserved for the single end-of-interview report call.

Limits are configurable because Gemini quotas vary by account tier. Requests
reserve both prompt and maximum completion tokens before dispatch. GPT-OSS has
a deliberately small local allowance so it can never bottleneck the pipeline.
"""
import os
import re
import time
import threading
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

from utils.config import OUTPUTS_DIR, PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GEMINI_MODEL = "gemini-3.1-flash-lite"
GPT_OSS_MODEL = "openai/gpt-oss-120b"

# Task-specific routes. Keep these names explicit so changing one workload does
# not accidentally change the limits or quality of every other workload.
CV_PARSE_MODEL = GEMINI_MODEL
DEEP_MATCH_MODEL = GEMINI_MODEL
QUESTION_BANK_MODEL = GEMINI_MODEL
JD_ANALYSIS_MODEL = GEMINI_MODEL
INTERVIEW_MODEL = GEMINI_MODEL
INTERVIEW_SCORING_MODEL = GEMINI_MODEL
INTERVIEW_REPORT_MODEL = GPT_OSS_MODEL
CV_OPTIMIZE_MODEL = GEMINI_MODEL

PROVIDER_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
}
PROVIDER_KEYS: dict[str, str | None] = {
    "groq": GROQ_API_KEY,
}

def _env_int(name: str, default: int) -> int:
    """Read a positive integer limit while keeping startup failure-proof."""
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


# Defaults keep a small safety margin below this project's Gemini limits
# (15 RPM / 250K TPM / 500 RPD). They remain overridable in .env if the account
# tier changes. GPT-OSS stays far below Groq's published limits.
MODEL_CONFIGS: dict[str, dict] = {
    GEMINI_MODEL: {
        "rpm": _env_int("GEMINI_RPM", 14),
        "tpm": _env_int("GEMINI_TPM", 230_000),
        "rpd": _env_int("GEMINI_RPD", 470),
        "provider": "google",
        "max_concurrency": _env_int("GEMINI_MAX_CONCURRENCY", 5),
        "batch_match": 20,
        "jd_truncate": 3_000,
        "max_tokens": 3_072,
        # Never turn a failed bulk Gemini run into dozens of scarce GPT calls.
        "fallback": None,
    },
    GPT_OSS_MODEL: {
        "rpm": _env_int("GPT_OSS_RPM", 10),
        "tpm": _env_int("GPT_OSS_TPM", 4_000),
        "rpd": _env_int("GPT_OSS_RPD", 100),
        "tpd": _env_int("GPT_OSS_TPD", 50_000),
        "provider": "groq",
        "max_concurrency": 1,
        "batch_match": 4,
        "jd_truncate": 1_200,
        "max_tokens": 1_536,
        "fallback": GEMINI_MODEL,
    },
}

google_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
executor = ThreadPoolExecutor(max_workers=6)
_thread_local = threading.local()

_request_windows: dict[str, deque[float]] = {}
_token_windows: dict[str, deque[tuple[float, int]]] = {}
_daily_windows: dict[str, deque[float]] = {}
_daily_token_windows: dict[str, deque[tuple[float, int]]] = {}
_pacing_locks: dict[str, threading.Lock] = {}
_pacing_meta_lock = threading.Lock()
_quota_state_lock = threading.Lock()
_quota_state_file = OUTPUTS_DIR / "llm_quota_state.json"


def _load_daily_windows() -> None:
    """Restore the rolling daily budget after a server restart."""
    try:
        raw = json.loads(_quota_state_file.read_text(encoding="utf-8"))
        cutoff = time.time() - 86_400
        request_state = raw.get("requests", raw) if isinstance(raw, dict) else {}
        token_state = raw.get("tokens", {}) if isinstance(raw, dict) else {}
        for model, timestamps in request_state.items():
            if model in MODEL_CONFIGS and isinstance(timestamps, list):
                _daily_windows[model] = deque(
                    ts for ts in timestamps if isinstance(ts, (int, float)) and ts > cutoff
                )
        for model, entries in token_state.items():
            if model in MODEL_CONFIGS and isinstance(entries, list):
                _daily_token_windows[model] = deque(
                    (entry[0], entry[1])
                    for entry in entries
                    if isinstance(entry, list)
                    and len(entry) == 2
                    and isinstance(entry[0], (int, float))
                    and isinstance(entry[1], (int, float))
                    and entry[0] > cutoff
                )
    except (OSError, json.JSONDecodeError, TypeError):
        # A missing or interrupted state file must never stop the application.
        pass


def _persist_daily_windows() -> None:
    """Atomically persist only non-secret quota timestamps."""
    with _quota_state_lock:
        try:
            _quota_state_file.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "requests": {model: list(window) for model, window in _daily_windows.items()},
                "tokens": {model: list(window) for model, window in _daily_token_windows.items()},
            }
            tmp_file = _quota_state_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp_file, _quota_state_file)
        except OSError as exc:
            print(f"[!] Could not persist LLM quota state: {exc}")


_load_daily_windows()


def _get_pacing_lock(model: str) -> threading.Lock:
    with _pacing_meta_lock:
        return _pacing_locks.setdefault(model, threading.Lock())


def get_config(model_name: str | None = None) -> dict:
    """Return a registered model configuration or the Gemini default."""
    return MODEL_CONFIGS.get(model_name or GEMINI_MODEL, MODEL_CONFIGS[GEMINI_MODEL])


def estimate_tokens(text: str | None) -> int:
    """Conservative English-text estimate used only for local quota pacing."""
    return len(text or "") // 4


def _get_http_session() -> requests.Session:
    session = getattr(_thread_local, "http_session", None)
    if session is None:
        session = requests.Session()
        _thread_local.http_session = session
    return session


def _reserve_quota(model: str, expected_tokens: int) -> bool:
    """Reserve free-tier capacity before dispatching a request.

    Returns False instead of waiting for a daily reset. The caller can then use
    its fallback provider without sending a request that would be rate-limited.
    """
    cfg = get_config(model)
    rpm = cfg["rpm"]
    tpm = cfg["tpm"]
    rpd = cfg["rpd"]
    tpd = cfg.get("tpd")

    if expected_tokens > tpm:
        print(f"[-] {model} prompt budget ({expected_tokens}) exceeds local TPM budget ({tpm}).")
        return False

    with _get_pacing_lock(model):
        now = time.time()
        request_window = _request_windows.setdefault(model, deque())
        token_window = _token_windows.setdefault(model, deque())
        daily_window = _daily_windows.setdefault(model, deque())
        daily_token_window = _daily_token_windows.setdefault(model, deque())

        while request_window and request_window[0] <= now - 60:
            request_window.popleft()
        while token_window and token_window[0][0] <= now - 60:
            token_window.popleft()
        while daily_window and daily_window[0] <= now - 86_400:
            daily_window.popleft()
        while daily_token_window and daily_token_window[0][0] <= now - 86_400:
            daily_token_window.popleft()

        if len(daily_window) >= rpd:
            print(f"[-] {model} local daily request budget exhausted; using fallback if available.")
            return False
        daily_token_total = sum(tokens for _, tokens in daily_token_window)
        if tpd and daily_token_total + expected_tokens > tpd:
            print(f"[-] {model} local daily token budget exhausted; using fallback if available.")
            return False

        token_total = sum(tokens for _, tokens in token_window)
        wait_until = now
        if len(request_window) >= rpm:
            wait_until = max(wait_until, request_window[0] + 60)
        if token_total + expected_tokens > tpm and token_window:
            wait_until = max(wait_until, token_window[0][0] + 60)

        planned_time = wait_until
        request_window.append(planned_time)
        token_window.append((planned_time, expected_tokens))
        daily_window.append(planned_time)
        daily_token_window.append((planned_time, expected_tokens))

    _persist_daily_windows()

    wait_time = max(planned_time - now, 0.0)
    if wait_time:
        print(f"[*] Pacing {model}: waiting {wait_time:.1f}s to stay within quota.")
        time.sleep(wait_time)
    return True


def _fallback_for(cfg: dict, fallback_model: str | bool | None) -> str | None:
    if fallback_model is False:
        return None
    if isinstance(fallback_model, str):
        return fallback_model or None
    return cfg.get("fallback")


def _transient_retry_delay(exc: Exception) -> float | None:
    """Return a bounded provider-requested delay for transient Gemini errors."""
    message = str(exc)
    lowered = message.lower()
    if not any(marker in lowered for marker in ("429", "503", "resource_exhausted", "unavailable")):
        return None
    match = re.search(r"(?:retry(?:delay| in)?[^0-9]{0,20})(\d+(?:\.\d+)?)\s*s", message, re.I)
    return min(max(float(match.group(1)), 1.0), 30.0) if match else 2.0


def ai_request(
    prompt: str,
    response_format: dict | None = None,
    model: str = GEMINI_MODEL,
    system_instruction: str | None = None,
    attempted_models: list[str] | None = None,
    fallback_model: str | bool | None = None,
    max_output_tokens: int | None = None,
) -> str | None:
    """Run one request after reserving RPM, TPM, and RPD capacity.

    `fallback_model=False` keeps bulk or user-triggered work on its selected
    provider instead of unexpectedly consuming another provider's quota.
    """
    attempted_models = attempted_models or []
    if model in attempted_models:
        return None
    attempted_models.append(model)

    cfg = get_config(model)
    max_tokens = min(max_output_tokens or cfg["max_tokens"], cfg["max_tokens"])
    expected_tokens = (
        estimate_tokens(prompt)
        + estimate_tokens(system_instruction)
        + max_tokens
    )
    fallback = _fallback_for(cfg, fallback_model)

    if not _reserve_quota(model, expected_tokens):
        if fallback and fallback not in attempted_models:
            return ai_request(
                prompt, response_format, fallback, system_instruction,
                attempted_models, None, max_output_tokens,
            )
        return None

    result = None
    for attempt in range(2):
        try:
            provider = cfg["provider"]
            if provider == "google":
                if not google_client:
                    print("[-] Google client not initialized (missing GEMINI_API_KEY).")
                    break
                response_mime = "application/json" if response_format else "text/plain"
                response = google_client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type=response_mime,
                        system_instruction=system_instruction,
                        max_output_tokens=max_tokens,
                    ),
                )
                result = response.text
            else:
                result = _http_request(prompt, response_format, model, system_instruction, max_tokens)
            break
        except Exception as exc:
            delay = _transient_retry_delay(exc)
            if attempt == 0 and delay is not None:
                print(f"[*] {model} transient limit/capacity response; retrying in {delay:.1f}s.")
                time.sleep(delay)
                if _reserve_quota(model, expected_tokens):
                    continue
            print(f"[-] {model} request failed: {exc}")
            break

    if result is None and fallback and fallback not in attempted_models:
        print(f"[!] {model} unavailable; falling back to {fallback}.")
        return ai_request(
            prompt, response_format, fallback, system_instruction,
            attempted_models, None, max_output_tokens,
        )
    return result


def _http_request(
    prompt: str,
    response_format: dict | None,
    model: str,
    system_instruction: str | None = None,
    max_tokens: int | None = None,
) -> str | None:
    """OpenAI-compatible handler for the remaining Groq model."""
    cfg = get_config(model)
    auth = PROVIDER_KEYS["groq"]
    if not auth:
        print("[-] Missing GROQ_API_KEY.")
        return None

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens or cfg["max_tokens"],
    }
    if response_format:
        payload["response_format"] = response_format

    try:
        response = _get_http_session().post(
            PROVIDER_URLS["groq"],
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {auth}"},
            json=payload,
            timeout=60,
        )
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        if response.status_code == 429:
            print(f"[-] {model} returned 429 despite local pacing; falling back.")
        else:
            print(f"[-] {model} HTTP {response.status_code}: {response.text[:200]}")
    except requests.RequestException as exc:
        print(f"[-] {model} HTTP request failed: {exc}")
    return None
