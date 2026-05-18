"""
config.py - Application configuration
"""

import os
from dotenv import load_dotenv

# Load .env
load_dotenv(
    dotenv_path=os.path.join(
        os.path.dirname(__file__),
        "..",
        ".env"
    )
)


class Settings:

    # =====================================================
    # GROQ CONFIG
    # =====================================================
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    LLM_MODEL: str = "llama-3.3-70b-versatile"

    TEMPERATURE: float = 0.3

    MAX_TOKENS: int = 300

    # =====================================================
    # DATABASE
    # =====================================================
    _db_path: str = os.path.join(
        os.path.dirname(__file__),
        "realitycheck.db"
    )

    _env_db = os.getenv("DATABASE_URL")
    if _env_db and "ahdbviizcdazmxuigkal" in _env_db:
        _env_db = None  # Force fallback if it's the broken IPv6 supabase URL
        
    DATABASE_URL: str = _env_db or f"sqlite:///{_db_path}"

    # =====================================================
    # FIELD ORDER
    # =====================================================
    FIELD_PRIORITY: list[str] = [
        "name",
        "branch",
        "semester_or_year",
        "cgpa",
        "target_role",
        "skills",
        "projects",
        "github_url",
        "leetcode_url",
        "internships",
        "certifications",
        "hackathons_participated",
        "hackathons_won",
        "communication_confidence",
    ]


settings = Settings()