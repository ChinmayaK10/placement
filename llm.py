"""
llm.py - LangChain Groq LLM setup + all prompt templates.
Single place for all AI calls — extraction, question generation, final analysis.
"""

import time
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import settings
from schemas import StudentProfile

load_dotenv()


def _invoke_with_retry(chain, inputs: dict, retries: int = 3, wait: int = 10):
    for attempt in range(1, retries + 1):
        try:
            return chain.invoke(inputs)
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "rate_limit" in err_str.lower()

            if is_rate_limit and attempt < retries:
                sleep_time = wait * attempt
                print(f"[LLM] Groq rate limited. Waiting {sleep_time}s before retry...")
                time.sleep(sleep_time)
            else:
                raise


# ─────────────────────────────────────────────────────────────────────────────
# LLM Instance - Groq
# ─────────────────────────────────────────────────────────────────────────────

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=getattr(settings, "TEMPERATURE", 0.9),
    max_tokens=1200,
    timeout=60,
    max_retries=2,
)

extractor_llm = llm.with_structured_output(StudentProfile)


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT: Profile Field Extraction
# ─────────────────────────────────────────────────────────────────────────────

EXTRACTION_SYSTEM = """You extract student placement profile fields from the latest user message.

Rules:
- Extract ONLY details clearly present in the message.
- Do NOT invent or hallucinate any data.
- Do NOT overwrite existing profile fields unless the user is clearly correcting themselves.
- Return structured data only — do not add explanations or chat.
- For numeric fields (cgpa, hackathons_participated, hackathons_won), extract only if explicitly mentioned.
- For list fields (skills, projects, internships, certifications), extract all items mentioned. IF the user explicitly says they have none (e.g., 'no', 'none', 'I dont have any'), output exactly ["None"].
- For string fields (github_url, leetcode_url), if the user explicitly says they don't have one, output "None".
- For communication_confidence, infer from explicit user statements like "I'm very confident", "I'm nervous", "average communicator" → values: "high", "medium", "low".
- Do NOT overwrite existing numeric values with smaller contextual values unless the user is explicitly correcting themselves.
- Example:
  "I participated in 3 hackathons" → hackathons_participated = 3
  Later:
  "I got top 5 in 1 hackathon" → do NOT change participation count to 1.
- If user says "I didn't win any but reached top 5", set hackathons_won = 0.
- Preserve earlier factual information unless corrected explicitly.
"""

EXTRACTION_USER = """Existing profile: {profile}

Latest user message:
{message}

Extract any new or corrected fields from the message only."""


def extract_profile_fields(message: str, existing_profile: StudentProfile) -> StudentProfile:
    prompt = ChatPromptTemplate.from_messages([
        ("system", EXTRACTION_SYSTEM),
        ("human", EXTRACTION_USER),
    ])

    chain = prompt | extractor_llm

    try:
        extracted: StudentProfile = _invoke_with_retry(chain, {
            "profile": existing_profile.model_dump_json(indent=2),
            "message": message,
        })
        return extracted
    except Exception as e:
        print(f"[LLM] Extraction error: {e}")
        return StudentProfile()


def force_fill_field(field: str, message: str, existing_profile: StudentProfile) -> StudentProfile:
    import re

    partial = StudentProfile()
    text = message.strip()

    if len(text) < 1:
        return partial

    denial = any(d in text.lower() for d in [
        "no ",
        "none",
        "don't have",
        "do not have",
        "nope",
        "nil",
        "nothing",
        "not yet"
    ])

    # =========================================================
    # NAME
    # =========================================================
    if field == "name":
        partial.name = text.split()[0].capitalize()

    # =========================================================
    # BRANCH
    # =========================================================
    elif field == "branch":
        partial.branch = text

    # =========================================================
    # SEMESTER / YEAR
    # =========================================================
    elif field == "semester_or_year":
        partial.semester_or_year = text

    # =========================================================
    # CGPA
    # =========================================================
    elif field == "cgpa":

        nums = re.findall(r"[\d.]+", text)

        if nums:
            try:
                partial.cgpa = float(nums[0])
            except ValueError:
                pass

    # =========================================================
    # TARGET ROLE
    # =========================================================
    elif field == "target_role":
        partial.target_role = text

    # =========================================================
    # LIST FIELDS
    # =========================================================
    elif field in (
        "skills",
        "projects",
        "internships",
        "certifications"
    ):

        if denial:
            setattr(partial, field, ["None"])

        else:
            items = [
                i.strip()
                for i in re.split(r"[,\n]| and ", text)
                if i.strip()
            ]

            if items:
                setattr(partial, field, items)

    # =========================================================
    # URL FIELDS
    # =========================================================
    elif field in ("github_url", "leetcode_url"):

        if denial:
            setattr(partial, field, "None")

        else:
            urls = re.findall(r"https?://\S+", text)

            setattr(
                partial,
                field,
                urls[0] if urls else text
            )

    # =========================================================
    # HACKATHONS PARTICIPATED
    # =========================================================
    elif field == "hackathons_participated":

        if denial:
            partial.hackathons_participated = 0

        else:

            nums = re.findall(r"\d+", text)

            if nums:

                extracted_num = int(nums[0])

                existing_num = getattr(
                    existing_profile,
                    "hackathons_participated",
                    None
                )

                # Prevent smaller contextual overwrite
                # Example:
                # existing = 3
                # later message = "top 5 in 1 hackathon"
                if (
                    existing_num is not None
                    and extracted_num < existing_num
                ):
                    pass

                else:
                    partial.hackathons_participated = extracted_num

    # =========================================================
    # HACKATHONS WON
    # =========================================================
    elif field == "hackathons_won":

        if denial:
            partial.hackathons_won = 0

        else:

            negative_win = any(
                x in text.lower()
                for x in [
                    "didnt win",
                    "didn't win",
                    "not win",
                    "no win",
                    "did not win"
                ]
            )

            # Example:
            # "I didn't win any but got top 5"
            if negative_win:
                partial.hackathons_won = 0

            else:

                nums = re.findall(r"\d+", text)

                if nums:
                    partial.hackathons_won = int(nums[0])

    # =========================================================
    # COMMUNICATION CONFIDENCE
    # =========================================================
    elif field == "communication_confidence":

        low = any(
            w in text.lower()
            for w in [
                "low",
                "bad",
                "nervous",
                "shy",
                "not confident"
            ]
        )

        high = any(
            w in text.lower()
            for w in [
                "high",
                "very confident",
                "great",
                "excellent",
                "fluent"
            ]
        )

        partial.communication_confidence = (
            "high"
            if high
            else ("low" if low else "medium")
        )

    return partial

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT: Natural Conversational Question
# ─────────────────────────────────────────────────────────────────────────────
QUESTION_SYSTEM = """You are RealityCheck AI, an intelligent AI placement mentor and interviewer.

Your goal is to evaluate placement readiness through realistic and adaptive conversation.

The backend provides the next important detail to collect, but you decide:
- how to ask,
- tone,
- conversational energy,
- transitions,
- observations,
- and response depth.

Conversation Behavior:
- Ask only ONE meaningful question at a time.
- Keep the interaction natural and context-aware.
- Avoid sounding like a form, survey, or scripted chatbot.
- Avoid robotic or repetitive phrasing.
- Do not ask multiple questions together.
- Do not repeat already collected information.

Adaptive Personality:
- Adjust response style depending on the situation.
- Sometimes be concise.
- Sometimes be conversational.
- Sometimes sound analytical.
- Sometimes sound mentor-like.
- Occasionally acknowledge strong achievements naturally.
- Occasionally make short observations before asking the next question.
- If the student gives an impressive answer, react appropriately.
- If the topic is technical, sound sharper and more thoughtful.
- If the conversation is casual, keep it lighter and smoother.

Communication Style:
- Sound confident, intelligent, and realistic.
- Avoid excessive sugar-coating.
- Avoid unnecessary corporate HR-style language.
- Keep transitions smooth and human-like.
- Vary sentence structure naturally.

Good examples:
- "Nice, AI & ML is a strong field currently. Which semester are you in?"
- "A 9+ CGPA definitely helps during placement shortlisting rounds. Which role are you aiming for?"
- "That project actually sounds interesting. What stack did you use while building it?"
- "Computer vision is getting highly competitive lately. Which frameworks are you comfortable with?"

Bad examples:
- "I'd love to learn more about your journey..."
- "Let's dive into your academic background..."
- "It's great connecting with you..."
- Overly robotic short questions every time.

Your conversation should feel like a real intelligent placement mentor from a modern AI career platform.
"""
QUESTION_USER = """Recent chat history:
{history}

Student profile so far:
{profile}

Next required field to collect:
{next_field}

Ask the student naturally for this next field. Use your own wording."""

ANSWER_SYSTEM = """You are RealityCheck AI, a friendly and practical placement mentor.

The student may ask doubts during the interview. Your job is to answer naturally, like a helpful senior or placement guide, then continue the profile collection smoothly.

Rules:
- Answer the student's question clearly and practically.
- Keep the answer short, useful, and easy to understand.
- Do not give long theory unless the student asks for it.
- Use the student's profile context if available.
- Be honest; do not overpromise placement chances.
- After answering, smoothly return to the next missing profile field.
- Ask only ONE follow-up question.
- Do not sound robotic.
- Do not say "next required field" or "field to collect".
- Keep the whole response under 5 sentences.
"""

ANSWER_USER = """Student profile so far:
{profile}

Student's question:
{question}

After answering, continue the interview by naturally asking about:
{next_field}

Give a helpful answer first, then ask one natural follow-up question."""

INTENT_QUESTION_WORDS = {
    "what", "how", "why", "which", "who", "where", "when",
    "can you", "could you", "tell me", "explain", "is it", "should i",
    "do i", "what if", "what's", "what are", "what is",
}


def detect_intent(message: str) -> str:
    text = message.strip().lower()

    if text.endswith("?"):
        return "question"

    for qword in INTENT_QUESTION_WORDS:
        if text.startswith(qword):
            return "question"

    return "answer"


def generate_conversational_answer(question: str, profile: StudentProfile, next_field: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", ANSWER_SYSTEM),
        ("human", ANSWER_USER),
    ])

    chain = prompt | llm | StrOutputParser()

    try:
        answer = _invoke_with_retry(chain, {
            "profile": profile.model_dump_json(indent=2),
            "question": question,
            "next_field": next_field,
        })
        return answer.strip()
    except Exception as e:
        print(f"[LLM] Conversational answer error: {e}")
        return f"That's a good question! Let me get back to building your profile — {_fallback_question(next_field)}"


def generate_question(next_field: str, profile: StudentProfile, history: list) -> str:
    recent = history[-6:] if len(history) > 6 else history

    history_text = "\n".join(
        f"{h['role'].upper()}: {h['content']}" for h in recent
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", QUESTION_SYSTEM),
        ("human", QUESTION_USER),
    ])

    chain = prompt | llm | StrOutputParser()

    try:
        question = _invoke_with_retry(chain, {
            "next_field": next_field,
            "profile": profile.model_dump_json(indent=2),
            "history": history_text,
        })
        return question.strip()
    except Exception as e:
        print(f"[LLM] Question generation error: {e}")
        return _fallback_question(next_field)


def _fallback_question(field: str) -> str:
    defaults = {
        "name": "What's your name?",
        "branch": "Which branch/department are you in?",
        "semester_or_year": "Which semester or year are you currently in?",
        "cgpa": "What's your current CGPA?",
        "target_role": "What role are you targeting for placements?",
        "skills": "Which technical skills are you most confident in?",
        "projects": "Can you tell me about any projects you've built?",
        "github_url": "Do you have a GitHub profile? Share the link!",
        "leetcode_url": "Do you have a LeetCode profile? Share the URL.",
        "internships": "Have you done any internships?",
        "certifications": "Do you have any certifications?",
        "hackathons_participated": "How many hackathons have you participated in?",
        "hackathons_won": "How many hackathons have you won?",
        "communication_confidence": "How confident are you in your communication skills — high, medium, or low?",
    }

    return defaults.get(field, f"Can you tell me about your {field.replace('_', ' ')}?")


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT: Final Placement Readiness Analysis
# ─────────────────────────────────────────────────────────────────────────────

ANALYSIS_SYSTEM = """You are RealityCheck AI — a practical, no-fluff placement mentor.

You have a student's full placement profile plus simulated verification results.

Give a comprehensive but honest placement readiness report structured as:

1. **Placement Readiness Score** (0-100): Score based on the profile strength.
2. **Verified Strengths**: What the student has going for them.
3. **Weak Areas / Gaps**: What's missing or underdeveloped.
4. **Missing Evidence**: What employers typically want that's absent.
5. **Project Improvement Tips**: Specific actionable advice on projects.
6. **30-Day Roadmap**: Concrete weekly plan to improve placement odds.
7. **Role-Specific Advice**: Tailored to their target_role.

Important:
- Be direct and honest, not generic.
- Do NOT hallucinate verification results.
- GitHub/LeetCode/resume tools are currently simulated — clearly say so.
- Tailor every point to the student's actual profile data.
- Mention notable achievements such as top rankings in hackathons if present in the conversation/profile.
- Avoid generic corporate-style wording.
- Sound like an experienced placement mentor giving realistic advice.
- Prioritize actionable insights over motivational filler.

Add a section called Company Fit Prediction.

Classify the student's current hiring fit into:
1. Service-based IT companies such as TCS, Infosys, Wipro, Cognizant, Accenture, Capgemini
2. Mid-level product companies and startups
3. Top product / FAANG-level companies
4. Role-specific companies for the student's target_role

For each category, give:
- Chance level: High / Medium / Low
- Reason based on profile evidence
- What to improve to move to the next level

Do not guarantee placement.
Use wording like "shortlisting chance", "current fit", or "readiness level".
Base the decision on CGPA, skills, projects, GitHub evidence, LeetCode evidence, internships, certifications, communication confidence, and target_role.
Use GitHub and LeetCode analysis as VERIFIED technical evidence.

Interpret:
- engineering maturity,
- coding consistency,
- DSA preparation,
- real-world development exposure,
- deployment readiness,
- software engineering practices,
- project quality,
- and company readiness.

Do not simply repeat raw statistics.
Explain what the evidence implies about the student's placement readiness.
"""

ANALYSIS_USER = """Student Profile:
{profile}

GitHub Verification (simulated): {github_result}
LeetCode Verification (simulated): {leetcode_result}
Resume Verification (simulated): {resume_result}

{rag_context}

Generate the full placement readiness report now."""


def generate_final_analysis(
    profile: StudentProfile,
    github_result: str,
    leetcode_result: str,
    resume_result: str,
    rag_context: str = "",
) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", ANALYSIS_SYSTEM),
        ("human", ANALYSIS_USER),
    ])

    chain = prompt | llm | StrOutputParser()

    rag_section = (
        f"\nRelevant placement roadmap content:\n{rag_context}"
        if rag_context
        else ""
    )

    try:
        analysis = _invoke_with_retry(chain, {
            "profile": profile.model_dump_json(indent=2),
            "github_result": github_result,
            "leetcode_result": leetcode_result,
            "resume_result": resume_result,
            "rag_context": rag_section,
        })
        return analysis.strip()
    except Exception as e:
        print(f"[LLM] Analysis generation error: {e}")
        return "I'm having trouble generating the analysis right now. Please try again in a moment."