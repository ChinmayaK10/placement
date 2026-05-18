"""
tools/resume_tool.py

Resume extraction + ATS evidence analyzer.
Supports:
- PDF resumes
- Image resumes: png/jpg/jpeg/webp
- GitHub/LeetCode/LinkedIn extraction
- Basic ATS quality signals
- Full raw resume evidence for final LLM reasoning

Install:
pip install pymupdf pillow pytesseract
"""

import os
import re
from typing import Optional

from schemas import StudentProfile


def extract_text_from_pdf(file_path: str) -> str:
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        text = ""

        for page in doc:
            text += page.get_text()

        doc.close()
        return text.strip()

    except Exception as e:
        return f"[PDF_EXTRACTION_FAILED] {str(e)}"


def extract_text_from_image(file_path: str) -> str:
    try:
        from PIL import Image
        import pytesseract

        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)

        return text.strip()

    except Exception as e:
        return f"[IMAGE_OCR_FAILED] {str(e)}"


def extract_resume_text(file_path: Optional[str]) -> str:
    if not file_path:
        return ""

    if not os.path.exists(file_path):
        return ""

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)

    if ext in [".png", ".jpg", ".jpeg", ".webp"]:
        return extract_text_from_image(file_path)

    return ""


def extract_urls(text: str) -> dict:
    github_url = None
    leetcode_url = None
    linkedin_url = None

    github_match = re.search(
        r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?",
        text,
        re.IGNORECASE,
    )

    leetcode_match = re.search(
        r"(?:https?://)?(?:www\.)?leetcode\.com/(?:u/)?[A-Za-z0-9_.-]+/?",
        text,
        re.IGNORECASE,
    )

    linkedin_match = re.search(
        r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_.-]+/?",
        text,
        re.IGNORECASE,
    )

    if github_match:
        github_url = github_match.group(0)
        if not github_url.startswith("http"):
            github_url = "https://" + github_url

    if leetcode_match:
        leetcode_url = leetcode_match.group(0)
        if not leetcode_url.startswith("http"):
            leetcode_url = "https://" + leetcode_url

    if linkedin_match:
        linkedin_url = linkedin_match.group(0)
        if not linkedin_url.startswith("http"):
            linkedin_url = "https://" + linkedin_url

    return {
        "github_url": github_url,
        "leetcode_url": leetcode_url,
        "linkedin_url": linkedin_url,
    }


def contains_any(text: str, words: list[str]) -> bool:
    return any(word.lower() in text for word in words)


def analyze_resume(
    profile: StudentProfile,
    resume_path: Optional[str] = None,
) -> str:
    if not resume_path:
        return "Resume not uploaded. Resume verification could not be performed."

    raw_text = extract_resume_text(resume_path)

    if not raw_text:
        return "Resume uploaded, but no readable text could be extracted."

    if raw_text.startswith("[PDF_EXTRACTION_FAILED]"):
        return raw_text

    if raw_text.startswith("[IMAGE_OCR_FAILED]"):
        return raw_text

    lower = raw_text.lower()

    urls = extract_urls(raw_text)

    github_url = urls["github_url"]
    leetcode_url = urls["leetcode_url"]
    linkedin_url = urls["linkedin_url"]

    # Auto-fill profile links from resume if missing
    if github_url and not profile.github_url:
        profile.github_url = github_url

    if leetcode_url and not profile.leetcode_url:
        profile.leetcode_url = leetcode_url

    if linkedin_url and hasattr(profile, "linkedin_url") and not profile.linkedin_url:
        profile.linkedin_url = linkedin_url

    strengths = []
    missing = []

    # Links
    if github_url:
        strengths.append("GitHub profile link detected")
    else:
        missing.append("GitHub profile link missing")

    if leetcode_url:
        strengths.append("LeetCode profile link detected")
    else:
        missing.append("LeetCode profile link missing")

    if linkedin_url:
        strengths.append("LinkedIn profile link detected")
    else:
        missing.append("LinkedIn profile link missing")

    # Projects
    if contains_any(
        lower,
        [
            "project",
            "projects",
            "developed",
            "built",
            "implemented",
            "designed",
            "created",
        ],
    ):
        strengths.append("project section/content detected")
    else:
        missing.append("project section weak or missing")

    # Experience / responsibility
    if contains_any(
        lower,
        [
            "internship",
            "experience",
            "worked at",
            "software engineer",
            "responsibility",
            "volunteer",
            "lead",
            "coordinator",
            "member",
        ],
    ):
        strengths.append("experience/responsibility evidence detected")
    else:
        missing.append("experience/responsibility section missing")

    # Education
    if contains_any(
        lower,
        [
            "cgpa",
            "gpa",
            "education",
            "b.e",
            "btech",
            "b.tech",
            "bachelor",
            "engineering",
            "semester",
            "class 12",
            "class 10",
            "percentage",
        ],
    ):
        strengths.append("education section detected")
    else:
        missing.append("education section weak or missing")

    # Certifications
    if contains_any(
        lower,
        [
            "certification",
            "certificate",
            "course",
            "certified",
        ],
    ):
        strengths.append("certification/course evidence detected")
    else:
        missing.append("certification section missing")

    # Achievements
    if contains_any(
        lower,
        [
            "hackathon",
            "winner",
            "runner-up",
            "runner up",
            "finalist",
            "achievement",
            "achievements",
            "top",
            "award",
            "organized",
            "volunteer",
        ],
    ):
        strengths.append("achievement/hackathon evidence detected")
    else:
        missing.append("achievement section missing")

    # Metrics
    if contains_any(
        lower,
        [
            "%",
            "accuracy",
            "precision",
            "recall",
            "latency",
            "performance",
            "f1-score",
            "improved",
            "reduced",
            "increased",
            "optimized",
        ],
    ):
        strengths.append("project metrics/results detected")
    else:
        missing.append("project metrics/results missing")

    # Action verbs
    if contains_any(
        lower,
        [
            "built",
            "developed",
            "implemented",
            "optimized",
            "deployed",
            "integrated",
            "trained",
            "evaluated",
            "created",
            "designed",
        ],
    ):
        strengths.append("action-oriented project wording detected")
    else:
        missing.append("project descriptions need stronger action verbs")

    # Resume length
    if len(raw_text) > 1000:
        strengths.append("resume has reasonable technical content")
    else:
        missing.append("resume appears under-detailed")

    ats_score = min(100, len(strengths) * 10)

    if ats_score >= 80:
        quality = "Strong ATS and placement-ready resume quality."
    elif ats_score >= 50:
        quality = "Moderate resume quality with improvement scope."
    else:
        quality = "Weak resume quality requiring major improvement."

    return f"""
Resume parsed successfully.

Extracted Links:
- GitHub: {github_url if github_url else "Not found"}
- LeetCode: {leetcode_url if leetcode_url else "Not found"}
- LinkedIn: {linkedin_url if linkedin_url else "Not found"}

ATS / Resume Strengths:
- {chr(10).join(strengths) if strengths else "Limited strong resume signals detected"}

Missing / Weak Resume Areas:
- {chr(10).join(missing) if missing else "No major missing sections detected"}

ATS Resume Quality Score:
- {ats_score}/100

Resume Quality Assessment:
- {quality}

Important Instruction For Final LLM:
Use the full resume evidence below to:
- infer technical skills,
- infer target role if possible,
- understand project complexity,
- identify tools/frameworks,
- detect engineering exposure,
- identify internships/certifications,
- evaluate written communication quality,
- compare resume evidence with GitHub and LeetCode verification.

Do not hallucinate unsupported claims.

Raw Resume Evidence:
{raw_text[:12000]}
""".strip()


def analyze_resume_structured(
    resume_path: Optional[str],
) -> dict:
    """
    Same logic as analyze_resume() but returns a structured dict
    suitable for direct JSON serialization in the /ats-analyze API endpoint.
    """
    if not resume_path or not os.path.exists(resume_path):
        return {
            "success": False,
            "error": "Resume file not found or not uploaded.",
        }

    raw_text = extract_resume_text(resume_path)

    if not raw_text:
        return {"success": False, "error": "No readable text could be extracted from the resume."}

    if raw_text.startswith("[PDF_EXTRACTION_FAILED]") or raw_text.startswith("[IMAGE_OCR_FAILED]"):
        return {"success": False, "error": raw_text}

    lower = raw_text.lower()
    urls = extract_urls(raw_text)

    github_url = urls["github_url"]
    leetcode_url = urls["leetcode_url"]
    linkedin_url = urls["linkedin_url"]

    strengths = []
    missing = []

    checks = [
        (github_url,                              "GitHub profile link detected",              "GitHub profile link missing"),
        (leetcode_url,                            "LeetCode profile link detected",            "LeetCode profile link missing"),
        (linkedin_url,                            "LinkedIn profile link detected",            "LinkedIn profile link missing"),
        (contains_any(lower, ["project", "projects", "developed", "built", "implemented", "designed", "created"]),
                                                  "Project section detected",                  "Project section weak or missing"),
        (contains_any(lower, ["internship", "experience", "worked at", "software engineer", "responsibility", "volunteer", "lead", "coordinator"]),
                                                  "Experience / responsibility section detected", "Experience section missing"),
        (contains_any(lower, ["cgpa", "gpa", "education", "b.e", "btech", "b.tech", "bachelor", "engineering", "semester"]),
                                                  "Education section detected",                "Education section weak or missing"),
        (contains_any(lower, ["certification", "certificate", "course", "certified"]),
                                                  "Certifications / courses detected",         "Certification section missing"),
        (contains_any(lower, ["hackathon", "winner", "runner-up", "finalist", "achievement", "award", "organized"]),
                                                  "Achievements / hackathons detected",        "Achievement section missing"),
        (contains_any(lower, ["%", "accuracy", "latency", "performance", "improved", "reduced", "increased", "optimized"]),
                                                  "Quantified project metrics detected",       "Project metrics / results missing"),
        (contains_any(lower, ["built", "developed", "implemented", "optimized", "deployed", "integrated", "trained"]),
                                                  "Strong action verbs detected",              "Weak action verbs in descriptions"),
        (len(raw_text) > 1000,                    "Sufficient resume content length",          "Resume appears under-detailed"),
    ]

    for passed, strength_msg, missing_msg in checks:
        if passed:
            strengths.append(strength_msg)
        else:
            missing.append(missing_msg)

    ats_score = min(100, len(strengths) * 10)

    if ats_score >= 80:
        quality_label = "Strong"
        quality_text = "Strong ATS and placement-ready resume quality."
    elif ats_score >= 50:
        quality_label = "Moderate"
        quality_text = "Moderate resume quality with improvement scope."
    else:
        quality_label = "Weak"
        quality_text = "Weak resume quality requiring major improvement."

    # Recruiter readability: proxy via formatting signals
    readability_score = 0
    readability_signals = [
        contains_any(lower, ["experience", "education", "skills", "projects"]),  # Section headers
        len(raw_text.splitlines()) > 20,   # Multi-line (not a wall of text)
        contains_any(lower, ["•", "-", "*", "–"]),  # Bullet points
        len(raw_text) < 8000,              # Not too long (2-page sweet spot)
    ]
    readability_score = sum(1 for s in readability_signals if s) * 25  # 0-100

    if readability_score >= 75:
        readability_grade = "A"
    elif readability_score >= 50:
        readability_grade = "B+"
    elif readability_score >= 25:
        readability_grade = "B-"
    else:
        readability_grade = "C"

    return {
        "success": True,
        "ats_score": ats_score,
        "quality_label": quality_label,
        "quality_text": quality_text,
        "readability_grade": readability_grade,
        "readability_pct": readability_score,
        "parsing_pct": min(100, int((len(raw_text) / max(len(raw_text), 500)) * 100)),
        "links": {
            "github": github_url,
            "leetcode": leetcode_url,
            "linkedin": linkedin_url,
        },
        "strengths": strengths,
        "missing": missing,
        "page_count": max(1, len(raw_text) // 2500),  # rough estimate
        "char_count": len(raw_text),
    }


# ─────────────────────────────────────────────────────────────────────────────
# LLM-POWERED DEEP RESUME ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

DEEP_ANALYSIS_SYSTEM = """You are RealityCheck AI — an expert placement analyst.

Given a student's resume text, return ONLY valid JSON (no markdown, no code fences, no extra text).

Exact structure required:
{
  "placement_score": <0-100>,
  "placement_label": "<Excellent|Strong|Moderate|Weak>",
  "summary": "<2 sentence honest assessment>",
  "experience_level": "<Fresher|Junior|Mid-level>",
  "target_role_inferred": "<role or null>",
  "skills_detected": ["<skill>"],
  "ats_keywords_present": ["<keyword>"],
  "ats_keywords_missing": ["<keyword>"],
  "strengths": [{"title": "<title>", "detail": "<1 sentence>"}],
  "gaps": [{"title": "<title>", "detail": "<1 sentence>", "fix": "<action>"}],
  "company_fit": [
    {"category": "Service-based IT (TCS, Infosys, Wipro)", "chance": "<High|Medium|Low>", "reason": "<brief>", "improve": "<tip>"},
    {"category": "Mid-level Product / Startups", "chance": "<High|Medium|Low>", "reason": "<brief>", "improve": "<tip>"},
    {"category": "Top Product / FAANG", "chance": "<High|Medium|Low>", "reason": "<brief>", "improve": "<tip>"}
  ],
  "roadmap": [
    {"week": "Week 1", "focus": "<area>", "tasks": ["<task>", "<task>"]},
    {"week": "Week 2", "focus": "<area>", "tasks": ["<task>", "<task>"]},
    {"week": "Week 3-4", "focus": "<area>", "tasks": ["<task>", "<task>"]}
  ]
}

Rules: Base everything on actual resume text. No hallucination. Return JSON only."""

DEEP_ANALYSIS_USER = """Resume Text:
{resume_text}

Analyze the above resume and return the JSON report."""


def analyze_resume_deep(resume_path: Optional[str]) -> dict:
    """
    LLM-powered deep resume analysis using Groq API directly.
    Uses response_format=json_object for guaranteed valid JSON output.
    Fast model: llama-3.1-8b-instant (~3-5s response time).
    """
    import json
    import os as _os

    if not resume_path or not os.path.exists(resume_path):
        return {"success": False, "error": "Resume file not found."}

    raw_text = extract_resume_text(resume_path)
    if not raw_text or raw_text.startswith("[PDF") or raw_text.startswith("[IMAGE"):
        return {"success": False, "error": "Could not extract text from resume."}

    # 3000 chars is plenty for 1-2 pages and keeps tokens low
    truncated = raw_text[:3000]

    user_prompt = (
        "Analyze this resume and return a JSON report.\n\n"
        "Resume Text:\n"
        + truncated +
        "\n\nReturn ONLY a JSON object with these exact keys:\n"
        "- placement_score (integer 0-100)\n"
        "- placement_label (one of: Excellent, Strong, Moderate, Weak)\n"
        "- summary (2 sentence assessment)\n"
        "- experience_level (one of: Fresher, Junior, Mid-level)\n"
        "- target_role_inferred (string or null)\n"
        "- skills_detected (array of skill strings found in resume)\n"
        "- ats_keywords_present (array of strong ATS keywords present)\n"
        "- ats_keywords_missing (array of important missing ATS keywords)\n"
        "- strengths (array of objects with title and detail keys)\n"
        "- gaps (array of objects with title, detail, and fix keys)\n"
        "- company_fit (array of 3 objects: each with category, chance, reason, improve)\n"
        "- roadmap (array of 3 objects: each with week, focus, tasks array)"
    )

    try:
        from groq import Groq

        client = Groq(api_key=_os.getenv("GROQ_API_KEY"))

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": DEEP_ANALYSIS_SYSTEM},
                {"role": "user",   "content": user_prompt},
            ],
            response_format={"type": "json_object"},  # ← guaranteed valid JSON
            temperature=0.1,
            max_tokens=1500,
            timeout=30,
        )

        raw = response.choices[0].message.content
        parsed = json.loads(raw)
        parsed["success"] = True
        return parsed

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON parse error: {e}"}
    except Exception as e:
        return {"success": False, "error": f"Groq API error: {str(e)}"}