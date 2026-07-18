"""
utils/audio.py — Unified audio I/O: TTS via edge-tts and STT via Groq Whisper.

Combines the previously separate tts.py and stt.py modules.

TTS:  Free, no API key, Microsoft neural voices via edge-tts.
STT:  Groq Whisper (2,000 req/day free, no credit card needed).
"""
import asyncio
import io
import os
import re

import edge_tts
import requests
from dotenv import load_dotenv

from utils.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")


# ── TTS ───────────────────────────────────────────────────────────────────────

VOICES = {
    "jenny":       "en-US-JennyNeural",
    "emma":        "en-US-EmmaNeural",
    "andrew":      "en-US-AndrewNeural",
    "christopher": "en-US-ChristopherNeural",
}
DEFAULT_VOICE = VOICES["jenny"]


async def stream_audio_chunks(text: str, voice: str = DEFAULT_VOICE):
    """
    Async generator that yields raw MP3 bytes chunk-by-chunk as edge-tts
    synthesizes them. Use this to stream audio directly to the browser
    without waiting for the full file to be generated first.
    """
    communicate = edge_tts.Communicate(text, voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            yield chunk["data"]


async def _synthesize_to_bytes_async(text: str, voice: str) -> bytes:
    """Collects all streaming chunks into a single bytes object in memory."""
    buf = io.BytesIO()
    async for chunk in stream_audio_chunks(text, voice):
        buf.write(chunk)
    return buf.getvalue()


def synthesize_bytes(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """
    Synchronous wrapper: generates TTS audio and returns raw MP3 bytes.
    Call via asyncio.to_thread() from FastAPI async routes.

    Uses a fresh event loop instead of asyncio.run() to avoid
    RuntimeError when called from a thread that already has a running loop.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_synthesize_to_bytes_async(text, voice))
    finally:
        loop.close()


# ── STT ───────────────────────────────────────────────────────────────────────

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
GROQ_STT_URL  = "https://api.groq.com/openai/v1/audio/transcriptions"
WHISPER_MODEL = "whisper-large-v3"

# Words/phrases that indicate the transcription picked up mic noise / silence
_SILENCE_PHRASES = {
    "you", "thank you", "thanks", "so thank you", "", "uh", "um", "hmm",
}


def _is_silence_or_filler(text: str) -> bool:
    """Treat punctuation-only and short acknowledgement transcripts as silence."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    return normalized in _SILENCE_PHRASES


def transcribe(audio_bytes: bytes, filename: str = "answer.webm") -> tuple[str, bool]:
    """
    Sends recorded candidate audio to Groq Whisper.

    Returns:
        (transcript_text, is_silent)
        is_silent=True means the clip was too short / just noise — caller should
        ask the candidate to repeat rather than crashing the session.
    """
    if not GROQ_API_KEY:
        print("[-] STT: GROQ_API_KEY not set")
        return "", True

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    data    = {"model": WHISPER_MODEL, "response_format": "json", "language": "en"}

    for attempt in range(2):   # one retry on failure
        files = {"file": (filename, audio_bytes, "audio/webm")}  # fresh each attempt
        try:
            r = requests.post(GROQ_STT_URL, headers=headers, files=files, data=data, timeout=30)
            if r.status_code == 200:
                text = r.json().get("text", "").strip()
                is_silent = _is_silence_or_filler(text)
                return text, is_silent
            print(f"[-] Whisper STT error {r.status_code} (attempt {attempt+1}): {r.text[:200]}")
        except Exception as e:
            print(f"[-] Whisper STT exception (attempt {attempt+1}): {e}")

    return "", True
