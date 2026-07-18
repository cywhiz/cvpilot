"""
pipeline/parse_cv.py — Stage 1: Extract and distil a CV into a structured matcher profile.
"""
import json
import pdfplumber

from utils.llm import ai_request, CV_PARSE_MODEL
from utils.prompts import CV_FULL_ANALYSIS_PROMPT, SYSTEM_RECRUITER_PERSONA
from utils.helpers import extract_json
from utils.config import CV_PROFILE_FILE, OUTPUTS_DIR, get_cv_file


def extract_pdf(file_obj) -> str:
    """Extracts raw text from a PDF file object using pdfplumber."""
    try:
        pages = []
        with pdfplumber.open(file_obj) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
        return "\n".join(pages).strip()
    except Exception as e:
        print(f"[-] PDF extraction error: {e}")
        return ""


def extract_docx(file_obj) -> str:
    """Extracts raw text from a DOCX file object using standard zipfile/xml."""
    import zipfile
    import xml.etree.ElementTree as ET
    try:
        try:
            file_obj.seek(0)
        except Exception:
            pass
        with zipfile.ZipFile(file_obj) as docx:
            xml_content = docx.read('word/document.xml')
            root = ET.fromstring(xml_content)
            ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            paragraphs = []
            for p in root.findall('.//w:p', ns):
                text_runs = []
                for t in p.findall('.//w:t', ns):
                    if t.text:
                        text_runs.append(t.text)
                if text_runs:
                    paragraphs.append("".join(text_runs))
            return "\n".join(paragraphs).strip()
    except Exception as e:
        print(f"[-] DOCX extraction error: {e}")
        return ""


def summarize_cv(cv_text: str) -> dict:
    """
    Distils raw CV text into matcher_profile + visual_insights via a single LLM call.
    Returns a dict with keys 'matcher_profile' and 'visual_insights'.

    The shared client reserves rate-limit capacity before dispatch and falls back
    from Gemini to the smaller Groq route only when capacity is unavailable.
    """
    _EMPTY = {"matcher_profile": {}, "visual_insights": {}}

    print("[*] Distilling CV into Matcher Profile...")
    try:
        content = ai_request(
            CV_FULL_ANALYSIS_PROMPT.format(cv_text=cv_text),
            response_format=None,
            model=CV_PARSE_MODEL,
            system_instruction=SYSTEM_RECRUITER_PERSONA,
        )
        if not content:
            print("[-] summarize_cv: LLM returned empty response. "
                  "Likely a rate-limit or TPM cap — check server logs.")
            return _EMPTY

        data = extract_json(content)
        if not data:
            print(f"[-] summarize_cv: JSON parse failed. Raw prefix: {content[:200]!r}")
            return _EMPTY

        profile = data.get("matcher_profile", {})
        if not profile:
            print(f"[-] summarize_cv: 'matcher_profile' key missing/empty. "
                  f"Keys received: {list(data.keys())}")
            return _EMPTY

        print(f"[+] CV analysed: {profile.get('seniority')} · {profile.get('years_experience')} yrs exp")
        return data

    except Exception as e:
        print(f"[-] summarize_cv error: {e}")

    print("[-] summarize_cv: failed — returning empty profile.")
    return _EMPTY



# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cv_file = get_cv_file()
    if not cv_file.exists():
        print(f"[-] CV not found at {cv_file}")
    else:
        print(f"[*] Reading {cv_file}")
        cv_text = cv_file.read_text(encoding="utf-8", errors="replace")
        profile = summarize_cv(cv_text)
        if profile.get("matcher_profile"):
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            import os
            tmp_cv = str(CV_PROFILE_FILE) + ".tmp"
            with open(tmp_cv, "w", encoding="utf-8") as f:
                json.dump(profile, f, indent=2, ensure_ascii=False)
            os.replace(tmp_cv, CV_PROFILE_FILE)
            print(f"[+] Saved to {CV_PROFILE_FILE}")
        else:
            print("[-] Failed to generate profile.")
