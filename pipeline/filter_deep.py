"""
pipeline/filter_deep.py — Stage 5: LLM deep semantic matching.

Receives top-N jobs from the embedding stage and produces a scored,
ranked list with rationale for each match.
"""
import asyncio
import json
import time

from utils.llm import ai_request, DEEP_MATCH_MODEL, get_config, executor
from utils.prompts import format_deep_analyze, SYSTEM_RECRUITER_PERSONA
from utils.helpers import extract_json
from utils.config import DEEP_SCORE_THRESHOLD, OUTPUTS_DIR


async def _analyze_batch(
    profile: dict,
    jd_list: list,
    semaphore: asyncio.Semaphore,
    jd_truncate: int = 2000,
    model: str = DEEP_MATCH_MODEL,
) -> list:
    """
    Sends one batch of JDs to the LLM for deep analysis.
    Retries internally for missing job IDs (up to 3 attempts).
    """
    async with semaphore:
        target_ids  = {j.get("id") for j in jd_list}
        all_matches: list[dict] = []
        loop         = asyncio.get_running_loop()
        current_jd_list = jd_list
        retry_delay = 1.0
        for attempt in range(3):
            try:
                prompt  = format_deep_analyze(
                    profile,
                    current_jd_list,
                    truncate_limit=jd_truncate,
                )
                # Capture current_jd_list by value via default arg to avoid
                # the classic Python late-binding closure bug.
                def _make_request(_prompt=prompt, _jds=current_jd_list):
                    return ai_request(
                        _prompt,
                        response_format={"type": "json_object"},
                        model=model,
                        system_instruction=SYSTEM_RECRUITER_PERSONA,
                        # Bulk matching must stay on its explicitly selected
                        # provider; never spill a large batch into scarce quota.
                        fallback_model=False,
                    )
                content = await loop.run_in_executor(executor, _make_request)
                if not content:
                    # Provider-level retries are handled by ai_request. Missing
                    # jobs remain visible in the pipeline result count.
                    return all_matches

                res = extract_json(content)
                if not res:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
                    continue

                new_matches = res if isinstance(res, list) else res.get("matches", [])

                # Keep valid objects even when an LLM emits one malformed item.
                validated_matches = []
                for m in new_matches if isinstance(new_matches, list) else []:
                    if not isinstance(m, dict) or not m.get("job_id"):
                        continue
                    try:
                        m["deep_score"] = max(0, min(100, int(m.get("deep_score", 0))))
                    except (TypeError, ValueError):
                        m["deep_score"] = 0
                    validated_matches.append(m)

                all_matches.extend(validated_matches)
                received_ids = {m.get("job_id") for m in all_matches if m.get("job_id")}
                missing_ids  = target_ids - received_ids

                if not missing_ids:
                    return all_matches

                print(f"[*] Batch missed {len(missing_ids)} jobs — retrying (attempt {attempt + 1})...")
                current_jd_list = [j for j in jd_list if j.get("id") in missing_ids]
                await asyncio.sleep(retry_delay)

            except Exception as e:
                print(f"[-] Deep batch error: {e}")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2

        return all_matches


async def _run_batches(
    profile: dict,
    jobs_to_score: list,
    model: str,
    concurrency: int,
    jd_truncate: int,
    batch_size: int,
) -> dict[str, dict]:
    """
    Shared batching helper used for both the primary model pass and the
    fallback model pass. Returns a {job_id: match_dict} map.

    Extracted to eliminate the near-identical primary/fallback code duplication
    that previously existed in analyze_jobs().
    """
    batches   = [jobs_to_score[i: i + batch_size] for i in range(0, len(jobs_to_score), batch_size)]
    semaphore = asyncio.Semaphore(concurrency)
    tasks     = [_analyze_batch(profile, b, semaphore, jd_truncate, model) for b in batches]
    results   = await asyncio.gather(*tasks)

    match_map: dict[str, dict] = {}
    for sublist in results:
        for m in sublist:
            if m.get("job_id"):
                match_map[m["job_id"]] = m
    return match_map


async def analyze_jobs(
    profile: dict,
    filtered_jobs: list,
    min_score: int = DEEP_SCORE_THRESHOLD,
) -> tuple[list, int, float, list]:
    """
    Deep-analyses a list of pre-filtered jobs against the candidate profile.

    Returns:
        (final_results, missing_count, elapsed_seconds, all_scored)
        - final_results: jobs with deep_score >= min_score, sorted descending.
        - all_scored:    ALL jobs that received a score (threshold-agnostic).
                         Use this for threshold-widening retries without re-running LLM.
    """
    if not filtered_jobs:
        print("[!] No jobs to analyse.")
        return [], 0, 0.0, []

    # Trim to LLM-relevant fields only
    jobs_to_analyse = [
        {
            "id":          j["id"],
            "url":         j.get("url", "#"),
            "title":       j["title"],
            "company":     j.get("company", "N/A"),
            "date":        j.get("date", ""),
            "description": j.get("description", ""),
            "embed_score": j.get("embed_score", 0),
        }
        for j in filtered_jobs
    ]

    # Capture config fresh per call (not at import time) so startup changes apply
    primary_cfg  = get_config(DEEP_MATCH_MODEL)
    batch_size   = primary_cfg.get("batch_match", 20)
    concurrency  = primary_cfg.get("max_concurrency", 5)
    jd_truncate  = primary_cfg.get("jd_truncate", 2000)

    start_time = time.perf_counter()

    # ── Primary model pass ────────────────────────────────────────────────────
    match_map = await _run_batches(
        profile, jobs_to_analyse, DEEP_MATCH_MODEL, concurrency, jd_truncate, batch_size
    )

    # ── Fallback pass for any jobs the primary model missed ───────────────────
    failed_jobs    = [j for j in jobs_to_analyse if j.get("id") not in match_map]
    fallback_model = primary_cfg.get("fallback")

    if failed_jobs and fallback_model:
        print(f"[!] {len(failed_jobs)} jobs failed with {DEEP_MATCH_MODEL}. "
              f"Retrying with fallback {fallback_model}...")
        fb_cfg = get_config(fallback_model)
        fb_map = await _run_batches(
            profile,
            failed_jobs,
            fallback_model,
            fb_cfg.get("max_concurrency", 2),
            fb_cfg.get("jd_truncate", 800),
            fb_cfg.get("batch_match", 10),
        )
        match_map.update(fb_map)

    # ── Assemble final results ────────────────────────────────────────────────
    final_results: list[dict] = []
    all_scored:    list[dict] = []
    missing_count = 0

    for job in jobs_to_analyse:
        jid = job.get("id")
        if jid in match_map:
            match_data                = match_map[jid]
            match_data["embed_score"] = job.get("embed_score", 0)  # copy — do NOT pop
            job["ai_match"]           = match_data
            raw_desc = job.get("description") or ""
            job["description_preview"] = raw_desc[:500].strip()
            all_scored.append(job)
            if match_data.get("deep_score", 0) >= min_score:
                final_results.append(job)
        else:
            missing_count += 1

    final_results.sort(key=lambda x: x.get("ai_match", {}).get("deep_score", 0), reverse=True)
    all_scored.sort(key=lambda x: x.get("ai_match", {}).get("deep_score", 0), reverse=True)
    elapsed = time.perf_counter() - start_time

    return final_results, missing_count, elapsed, all_scored


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from utils.config import CV_PROFILE_FILE, FILTERED_JOBS_FILE, FINAL_MATCHES_FILE

    if not CV_PROFILE_FILE.exists():
        print(f"[!] {CV_PROFILE_FILE} not found. Run parse_cv.py first.")
    elif not FILTERED_JOBS_FILE.exists():
        print(f"[!] {FILTERED_JOBS_FILE} not found. Run filter_embed.py first.")
    else:
        with open(CV_PROFILE_FILE, encoding="utf-8") as f:
            cv_data = json.load(f)
        with open(FILTERED_JOBS_FILE, encoding="utf-8") as f:
            filtered = json.load(f)

        profile = cv_data.get("matcher_profile", {})
        results, missed, elapsed, _ = asyncio.run(analyze_jobs(profile, filtered))

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(FINAL_MATCHES_FILE, "w", encoding="utf-8") as f:
            json.dump(results[:100], f, indent=2, ensure_ascii=False)
        print(f"[+] Saved {len(results)} matches to {FINAL_MATCHES_FILE}")
