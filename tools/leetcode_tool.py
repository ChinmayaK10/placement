"""
tools/leetcode_tool.py - Real LeetCode profile analyzer.
Uses LeetCode GraphQL API to verify solved problem stats.
"""

import re
import requests

from schemas import StudentProfile


# =========================================================
# EXTRACT USERNAME
# =========================================================

def extract_leetcode_username(url_or_username: str | None) -> str | None:

    if not url_or_username:
        return None

    text = url_or_username.strip()

    if text.lower() == "none":
        return None

    # Example:
    # https://leetcode.com/u/username/
    # https://leetcode.com/username/
    match = re.search(
        r"leetcode\.com/(?:u/)?([^/\s]+)/?",
        text
    )

    if match:
        return match.group(1)

    # User directly typed username
    if "/" not in text and "leetcode" not in text.lower():
        return text

    return None


# =========================================================
# ANALYZE LEETCODE
# =========================================================
def analyze_leetcode(profile: StudentProfile) -> str:

    username = extract_leetcode_username(
        profile.leetcode_url
    )

    if not username:
        return (
            "LeetCode profile not provided."
        )

    query = """
    query userProblemsSolved($username: String!) {
      matchedUser(username: $username) {
        username

        submitStatsGlobal {
          acSubmissionNum {
            difficulty
            count
            submissions
          }
        }

        profile {
          ranking
        }
      }
    }
    """

    try:

        response = requests.post(
            "https://leetcode.com/graphql",
            json={
                "query": query,
                "variables": {
                    "username": username
                },
            },
            headers={
                "Content-Type": "application/json",
                "Referer": f"https://leetcode.com/{username}/",
                "User-Agent": "Mozilla/5.0",
            },
            timeout=15,
        )

        response.raise_for_status()

        data = response.json()

        matched_user = (
            data.get("data", {})
            .get("matchedUser")
        )

        if not matched_user:

            return (
                f"LeetCode profile invalid "
                f"or private for username '{username}'."
            )

        stats = (
            matched_user["submitStatsGlobal"]
            ["acSubmissionNum"]
        )

        solved = {
            item["difficulty"]: item["count"]
            for item in stats
        }

        total = solved.get("All", 0)
        easy = solved.get("Easy", 0)
        medium = solved.get("Medium", 0)
        hard = solved.get("Hard", 0)

        # =====================================================
        # DSA LEVEL INFERENCE
        # =====================================================

        if total >= 700:
            level = "elite competitive-level DSA preparation"

        elif total >= 500:
            level = "very strong DSA preparation"

        elif total >= 250:
            level = "strong DSA preparation"

        elif total >= 100:
            level = "moderate DSA preparation"

        else:
            level = "beginner-to-intermediate DSA preparation"

        # =====================================================
        # CONCEPT COVERAGE ESTIMATION
        # =====================================================

        strong_topics = []
        moderate_topics = []
        weak_topics = []

        if medium >= 150:
            strong_topics.extend([
                "Arrays & Hashing",
                "Binary Search",
                "Trees",
                "Graph Traversal",
            ])

        elif medium >= 70:
            moderate_topics.extend([
                "Arrays",
                "Binary Search",
                "Trees",
            ])

        else:
            weak_topics.extend([
                "Medium-level DSA patterns"
            ])

        if hard >= 40:
            strong_topics.extend([
                "Dynamic Programming",
                "Advanced Graphs",
                "Hard Problem Solving",
            ])

        elif hard >= 15:
            moderate_topics.extend([
                "Dynamic Programming",
                "Graphs",
            ])

        else:
            weak_topics.extend([
                "Advanced DP",
                "Hard Graph Problems",
            ])

        if total >= 300:
            strong_topics.extend([
                "Problem-solving consistency",
                "Interview-style coding exposure",
            ])

        # =====================================================
        # RECOMMENDATIONS
        # =====================================================

        recommendations = []

        if hard < 20:
            recommendations.append(
                "Increase hard-level problem solving for top product companies."
            )

        if medium < 120:
            recommendations.append(
                "Strengthen medium-level interview problem practice."
            )

        recommendations.extend([
            "Practice Graph BFS/DFS problems.",
            "Solve more Dynamic Programming interview questions.",
            "Focus on company-style problems involving Trees and Sliding Window.",
        ])

        # =====================================================
        # COMPANY READINESS
        # =====================================================

        if total >= 500 and hard >= 40:
            company_fit = (
                "Suitable for strong product-company and "
                "FAANG-style interview preparation."
            )

        elif total >= 250:
            company_fit = (
                "Good readiness for mid-level product companies "
                "and strong service-company placements."
            )

        else:
            company_fit = (
                "Currently more aligned toward service-based "
                "company hiring preparation."
            )

        # =====================================================
        # FINAL RESPONSE
        # =====================================================

        return f"""
LeetCode verified successfully for username '{username}'.

Total solved: {total}
Easy solved: {easy}
Medium solved: {medium}
Hard solved: {hard}

Overall DSA Assessment:
{level}

Detected Concept Strengths:
{', '.join(strong_topics) if strong_topics else 'Developing foundational DSA exposure'}

Moderate Coverage:
{', '.join(moderate_topics) if moderate_topics else 'Limited moderate-level topic evidence'}

Weak / Missing Areas:
{', '.join(weak_topics) if weak_topics else 'No major weak areas detected from available data'}

Recommended Focus Areas:
- {' - '.join(recommendations)}

Company Readiness Insight:
{company_fit}
"""

    except requests.exceptions.RequestException as e:

        return (
            f"LeetCode verification failed "
            f"due to network/API issue: {str(e)}"
        )

    except Exception as e:

        return (
            f"LeetCode verification failed: {str(e)}"
        )