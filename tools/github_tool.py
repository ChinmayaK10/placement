"""
tools/github_tool.py - Advanced GitHub engineering analyzer.
Reads important repository files and evaluates engineering maturity.
"""

import re
import base64
import requests

from schemas import StudentProfile


# =========================================================
# EXTRACT USERNAME
# =========================================================

def extract_github_username(url_or_username: str | None) -> str | None:

    if not url_or_username:
        return None

    text = url_or_username.strip()

    if text.lower() == "none":
        return None

    match = re.search(
        r"github\.com/([^/\s]+)",
        text
    )

    if match:
        return match.group(1)

    if "/" not in text and "github" not in text.lower():
        return text

    return None


# =========================================================
# SIMPLE GET WRAPPER
# =========================================================

def github_get(url: str):

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "RealityCheck-AI",
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    if response.status_code == 404:
        return None

    response.raise_for_status()

    return response.json()


# =========================================================
# GET REPO FILES
# =========================================================

def get_repo_root_contents(owner: str, repo: str):

    url = (
        f"https://api.github.com/repos/"
        f"{owner}/{repo}/contents"
    )

    data = github_get(url)

    if not data or not isinstance(data, list):
        return []

    return data


# =========================================================
# READ IMPORTANT FILE
# =========================================================

def read_file(owner: str, repo: str, path: str):

    try:

        url = (
            f"https://api.github.com/repos/"
            f"{owner}/{repo}/contents/{path}"
        )

        data = github_get(url)

        if not data:
            return ""

        content = data.get("content")

        if not content:
            return ""

        decoded = base64.b64decode(content)

        return decoded.decode(
            "utf-8",
            errors="ignore"
        )[:4000]

    except Exception:
        return ""


# =========================================================
# DETECT ENGINEERING SIGNALS
# =========================================================

def analyze_repository(
    repo,
    root_items,
    important_files_content
):

    strengths = []
    missing = []
    detected = []

    root_names = [
        item["name"].lower()
        for item in root_items
    ]

    # =====================================================
    # README
    # =====================================================

    if "readme.md" in root_names:
        strengths.append(
            "README documentation present"
        )
    else:
        missing.append(
            "README documentation missing"
        )

    # =====================================================
    # ENVIRONMENT CONFIG
    # =====================================================

    if any(
        f in root_names
        for f in [
            ".env",
            ".env.example",
            "config.py"
        ]
    ):
        strengths.append(
            "environment/config management present"
        )
    else:
        missing.append(
            "environment variable handling missing"
        )

    # =====================================================
    # DEPENDENCY FILES
    # =====================================================

    if any(
        f in root_names
        for f in [
            "requirements.txt",
            "package.json",
            "pyproject.toml"
        ]
    ):
        strengths.append(
            "dependency management configured"
        )
    else:
        missing.append(
            "dependency management file missing"
        )

    # =====================================================
    # DEPLOYMENT
    # =====================================================

    if any(
        f in root_names
        for f in [
            "dockerfile",
            "docker-compose.yml",
            "vercel.json",
            "render.yaml"
        ]
    ):
        strengths.append(
            "deployment configuration detected"
        )
    else:
        missing.append(
            "deployment setup missing"
        )

    # =====================================================
    # TESTING
    # =====================================================

    if any(
        f in root_names
        for f in [
            "tests",
            "test",
            "pytest.ini"
        ]
    ):
        strengths.append(
            "testing structure present"
        )
    else:
        missing.append(
            "testing setup missing"
        )

    # =====================================================
    # CI/CD
    # =====================================================

    if ".github" in root_names:
        strengths.append(
            "CI/CD or GitHub workflow structure detected"
        )
    else:
        missing.append(
            "CI/CD workflow missing"
        )

    # =====================================================
    # FILE CONTENT ANALYSIS
    # =====================================================

    combined_code = "\n".join(
        important_files_content
    ).lower()

    # FastAPI
    if "fastapi" in combined_code:
        detected.append("FastAPI backend")

    # Flask
    if "flask" in combined_code:
        detected.append("Flask backend")

    # React
    if "react" in combined_code:
        detected.append("React frontend")

    # LangGraph
    if "langgraph" in combined_code:
        detected.append("LangGraph workflow")

    # LLM
    if any(
        x in combined_code
        for x in [
            "groq",
            "openai",
            "gemini",
            "llm"
        ]
    ):
        detected.append("LLM integration")

    # Authentication
    if any(
        x in combined_code
        for x in [
            "jwt",
            "oauth",
            "supabase",
            "bcrypt"
        ]
    ):
        detected.append("Authentication system")

    # Database
    if any(
        x in combined_code
        for x in [
            "sqlalchemy",
            "sqlite",
            "postgres",
            "mongodb"
        ]
    ):
        detected.append("Database integration")

    # Logging
    if "logging" in combined_code:
        strengths.append(
            "logging usage detected"
        )
    else:
        missing.append(
            "structured logging missing"
        )

    # Exception handling
    if "try:" in combined_code and "except" in combined_code:
        strengths.append(
            "exception handling detected"
        )
    else:
        missing.append(
            "limited exception handling"
        )

    # =====================================================
    # ENGINEERING SCORE
    # =====================================================

    score = min(
        len(strengths),
        10
    )

    return {
        "repo_name": repo["name"],
        "detected": detected,
        "strengths": strengths,
        "missing": missing,
        "score": score,
    }


# =========================================================
# MAIN ANALYZER
# =========================================================

def analyze_github(profile: StudentProfile) -> str:

    username = extract_github_username(
        profile.github_url
    )

    if not username:
        return (
            "GitHub profile not provided."
        )

    try:

        user = github_get(
            f"https://api.github.com/users/{username}"
        )

        if not user:
            return (
                f"GitHub profile not found "
                f"for username '{username}'."
            )

        repos = github_get(
            f"https://api.github.com/users/"
            f"{username}/repos"
            f"?sort=updated&direction=desc&per_page=10"
        )

        if not repos:
            return (
                f"No public repositories found "
                f"for '{username}'."
            )

        analyzed = []

        for repo in repos[:3]:

            if repo.get("fork"):
                continue

            owner = repo["owner"]["login"]
            repo_name = repo["name"]

            root_items = get_repo_root_contents(
                owner,
                repo_name
            )

            important_files = [
                "README.md",
                "requirements.txt",
                "package.json",
                "main.py",
                "app.py",
                "server.py",
                "config.py",
            ]

            contents = []

            for file in important_files:
                text = read_file(
                    owner,
                    repo_name,
                    file
                )

                if text:
                    contents.append(text)

            analyzed.append(
                analyze_repository(
                    repo,
                    root_items,
                    contents
                )
            )

        if not analyzed:
            return (
                f"GitHub verified for '{username}', "
                f"but no analyzable repositories found."
            )

        report = []

        for repo in analyzed:

            report.append(
                f"""
Repository: {repo['repo_name']}

Detected Engineering Components:
- {', '.join(repo['detected']) if repo['detected'] else 'Basic project structure'}

Strong Engineering Practices:
- {' - '.join(repo['strengths']) if repo['strengths'] else 'Limited professional engineering evidence'}

Missing Professional Practices:
- {' - '.join(repo['missing'][:5]) if repo['missing'] else 'No major missing practices detected'}

Engineering Quality Score:
{repo['score']}/10
"""
            )

        return f"""
GitHub verified successfully for username '{username}'.

Professional Engineering Review:

{''.join(report)}

Overall Observation:
The repositories were analyzed against modern software engineering and industry development practices including deployment readiness, modular structure, testing, configuration handling, documentation, backend/frontend architecture, and production-level engineering signals.
"""

    except requests.exceptions.RequestException as e:

        return (
            f"GitHub verification failed "
            f"due to API/network issue: {str(e)}"
        )

    except Exception as e:

        return (
            f"GitHub verification failed: {str(e)}"
        )