"""
utils/prompts.py — LLM prompts for all pipeline stages.

Changes:
  - Added QUESTION_BANK_PROMPT for Feature 5 (Smart Question Bank).
  - format_cv_optimize now uses CV_OPTIMIZE_PROMPT (no change in logic).
"""

# System Personas
SYSTEM_RECRUITER_PERSONA = "You are a Senior Technical Recruiter at a FAANG-level company with 15+ years of experience in technical screening and talent matching. Your evaluations are sharp, rigorous, and follow industry standards."

CV_FULL_ANALYSIS_PROMPT = """Analyze this CV and produce two objects: a high-precision Matcher Profile and a sharp Candidate Insight brief.

<cv_text>
{cv_text}
</cv_text>

Part 1: "matcher_profile"
- "ideal_titles": 5-8 specific titles this candidate fits RIGHT NOW.
- "core_stack": All technologies, programming languages, databases, tools, cloud services, libraries, frameworks, and methodologies explicitly mentioned or listed anywhere in the CV (e.g., Python, JavaScript, Flask, REST APIs, Git, GitHub, SQL, Azure, etc.). Extract everything; do not limit to 10-15.
- "years_experience": Integer. Sum all individual work durations in months, EXCLUDING GAPS between employment, then convert the total to the nearest whole year.
- "seniority": Junior | Mid | Senior | Staff | Principal.

Part 2: "visual_insights"
- "summary": 2-3 punchy sentences (seniority + years + stack + differentiator).
- "education": ["Degree, Institution", ...]
- "ideal_locations": ["City, Country", "Remote", etc.] 3-5 preferred locations or regions.
- "top_projects": 3-5 summaries (≤15 words each). Format: "Project Name: Brief one-line what it does/did". Source ONLY from the Projects section. DO NOT include URLs, websites, or external links.
- "achievements": 3-5 summaries (≤12 words each). Source FIRST from an explicit "Achievements" or "Awards" section in the CV if present. If not found, use key achievements from the Work/Job Experience section.

OUTPUT ONLY VALID JSON:
{{
  "matcher_profile": {{
    "ideal_titles": [],
    "core_stack": [],
    "seniority": "",
    "years_experience": 0
  }},
  "visual_insights": {{
    "summary": "",
    "education": [],
    "ideal_locations": [],
    "top_projects": [],
    "achievements": []
  }}
}}
"""

DEEP_FILTER_PROMPT = """Match candidate Profile against each job description. Be rigorous and specific.

Scoring:
85-100 = 60%+ required skills match, right seniority, right domain
70-84 = solid fit, 2-3 minor gaps, transferable experience covers rest
50-69 = notable gaps or seniority mismatch, needs ramp time
0-49 = wrong function, major skill gap, wrong domain

Rules:
1. Count required skills in candidate Profile. Weight primary skills 2x over nice-to-have.
2. Candidate below their level = acceptable. 2+ levels above → cap 60.
3. Tech equivalences: Frontend (React≈Vue≈Angular), TS≈JS, Cloud (AWS≈GCP≈Azure), DB (Postgres≈MySQL), Python (FastAPI≈Flask≈Django).
4. Same industry vertical (fintech, SaaS, AI/ML, healthtech) → +5.
5. Rationale MUST name top 1-2 matching skills AND main gap if < 85. Use professional recruiter language.
6. Weight embed_score ≥ 0.40 as a strong semantic alignment signal — it means the job vocabulary closely overlaps the candidate profile. An embed_score ≥ 0.40 with otherwise solid skills warrants ≥ 75. embed_score < 0.25 suggests weak overlap; apply extra scrutiny.

Candidate Profile:
Titles: {ideal_titles}
Stack: {core_stack}
Level: {seniority}
Exp: {years_experience} years

Jobs:
{jobs_text}

Output valid JSON only. Include every job ID. Array length must equal number of jobs.
{{
  "matches": [
    {{"job_id": "source_123", "deep_score": 85, "rationale": "Strong Python/FastAPI match; 6yr backend aligns with senior req."}}
  ]
}}
"""

CV_OPTIMIZE_PROMPT = """Rewrite this candidate's CV to be perfectly tailored for the target job while remaining truthful.

<original_cv>
{cv_text}
</original_cv>

<target_job>
Title: {job_title}
Company: {job_company}
Description: {job_description}
</target_job>

Rules:
1. Keep ALL real experience, education, and projects. Never fabricate.
2. Rewrite bullet points to emphasize keywords from the job description.
3. Strengthen bullets with metrics and impact language.
4. Clean, professional formatting.

Output the complete rewritten CV as plain text. No commentary.
"""

QUESTION_BANK_PROMPT = """You are a senior technical interviewer preparing for a structured mock interview.

Given the candidate's background and the job description below, generate exactly 10 realistic, role-specific interview questions that a hiring manager would actually ask. Cover a mix of question types.

Candidate Profile:
Titles: {ideal_titles}
Stack: {core_stack}
Level: {seniority}
Experience: {years_experience} years

Target Role: {job_title} at {job_company}
Job Description (excerpt):
{job_description}

Output ONLY valid JSON — no commentary, no markdown:
{{
  "questions": [
    {{
      "type": "behavioral|technical|situational|culture|role_specific",
      "question": "Full interview question text",
      "hint": "One-sentence STAR method tip or key thing to highlight in answer"
    }}
  ]
}}

Rules:
- Questions must be specific to this role and company, not generic.
- Include exactly 2 questions in each type: behavioral, technical (practical, not trivia), situational, culture/teamwork, and role_specific.
- Keep each question under 30 words.
- Hints should be practical coaching advice, not just restate the question.
"""


JD_ANALYSIS_PROMPT = """Analyze one candidate against one pasted job description. Be rigorous, specific, and truthful.

Scoring:
85-100 = strong match across required skills, seniority, and domain
70-84 = solid match with only 2-3 minor or transferable gaps
50-69 = partial match with notable skill, domain, or seniority gaps
0-49 = weak match or substantially different function

Candidate Profile:
Titles: {ideal_titles}
Stack: {core_stack}
Level: {seniority}
Experience: {years_experience} years
Profile summary: {profile_summary}

Pasted Job Description:
<job_description>
{job_description}
</job_description>

Return valid JSON only with this exact shape:
{{
  "job_title": "Role title inferred from the description, or Unknown role",
  "company": "Company inferred from the description, or Unknown company",
  "score": 78,
  "verdict": "Strong match|Good match|Partial match|Weak match",
  "role_summary": "Two concise sentences describing what this role actually requires.",
  "why_match": ["Specific evidence-based match", "Specific evidence-based match"],
  "gaps": ["Specific missing or uncertain requirement"],
  "recommendation": "Apply|Probably skip",
  "recommendation_detail": "One concise, actionable paragraph of no more than 50 words that includes any truthful CV emphasis; do not use bullets or point-form formatting."
}}

Rules:
1. Base every claim only on the supplied profile and job description.
2. Do not assume skills or experience absent from the profile.
3. Name 2-5 concrete matches and 0-4 concrete gaps.
4. Treat an unverified requirement as a gap, not a match.
5. Keep every list item under 25 words and role_summary under 70 words.
6. Score independently; do not inflate the score to encourage the candidate.
"""


def format_deep_analyze(profile, jd_objects, truncate_limit=2000):
    """
    Formats the deep-analysis prompt.
    Each job block includes its embed_score so the LLM can anchor its
    scoring on a quantitative signal rather than pure text impression.
    """
    def _job_block(j):
        embed = j.get("embed_score", 0)
        return (
            f"[ID: {j.get('id')}] {j.get('title')} @ {j.get('company')} "
            f"[Embed: {embed:.3f}]\n{j.get('description', '')[:truncate_limit]}"
        )

    jobs_text = "\n\n".join(_job_block(j) for j in jd_objects)
    return DEEP_FILTER_PROMPT.format(
        ideal_titles=", ".join(profile.get("ideal_titles", [])),
        core_stack=", ".join(profile.get("core_stack", [])),
        seniority=profile.get("seniority", "Not Specified"),
        years_experience=profile.get("years_experience", 0),
        jobs_text=jobs_text
    )


def format_jd_analysis(profile: dict, insights: dict, job_description: str) -> str:
    """Format the dedicated one-CV-to-one-JD analysis prompt."""
    return JD_ANALYSIS_PROMPT.format(
        ideal_titles=", ".join(profile.get("ideal_titles", [])),
        core_stack=", ".join(profile.get("core_stack", [])),
        seniority=profile.get("seniority", "Not specified"),
        years_experience=profile.get("years_experience", 0),
        profile_summary=insights.get("summary", "Not provided"),
        job_description=job_description,
    )


def format_cv_optimize(cv_text, job_title, job_company, job_description):
    return CV_OPTIMIZE_PROMPT.format(
        cv_text=cv_text,
        job_title=job_title,
        job_company=job_company,
        job_description=job_description[:2000]
    )


def format_question_bank(profile: dict, job: dict) -> str:
    """Formats the question bank prompt for a specific job + candidate profile."""
    return QUESTION_BANK_PROMPT.format(
        ideal_titles=", ".join(profile.get("ideal_titles", [])),
        core_stack=", ".join(profile.get("core_stack", [])),
        seniority=profile.get("seniority", "Mid"),
        years_experience=profile.get("years_experience", 0),
        job_title=job.get("title", "Software Engineer"),
        job_company=job.get("company", "the company"),
        job_description=(job.get("description", "") or "")[:1500],
    )
