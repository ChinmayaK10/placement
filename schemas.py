"""
schemas.py - Pydantic models for structured extraction, API I/O, and session state.

LangGraph state schema for RealityCheck AI.
Supports:
- conversational profile collection
- resume upload flow
- GitHub/LeetCode verification
- placement intelligence analysis
"""

import operator

from typing import (
    Annotated,
    Dict,
    List,
    Optional,
    Any,
)

from pydantic import (
    BaseModel,
    Field,
)


# =========================================================
# STUDENT PROFILE
# =========================================================

class StudentProfile(BaseModel):

    # Basic info
    name: Optional[str] = None
    branch: Optional[str] = None
    semester_or_year: Optional[str] = None
    cgpa: Optional[float] = None
    target_role: Optional[str] = None

    # Technical profile
    skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)

    # Links
    github_url: Optional[str] = None
    leetcode_url: Optional[str] = None
    linkedin_url: Optional[str] = None

    # Experience
    internships: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)

    # Achievements
    hackathons_participated: Optional[int] = None
    hackathons_won: Optional[int] = None

    # Communication
    communication_confidence: Optional[str] = None

    # =====================================================
    # GET MISSING FIELDS
    # =====================================================

    def get_missing_fields(
        self,
        priority_order: list[str]
    ) -> list[str]:

        missing = []

        for field in priority_order:

            value = getattr(
                self,
                field,
                None
            )

            if (
                value is None
                or value == []
                or value == ""
            ):
                missing.append(field)

        return missing

    # =====================================================
    # PROFILE COMPLETION CHECK
    # =====================================================

    def is_complete(
        self,
        priority_order: list[str]
    ) -> bool:

        return (
            len(
                self.get_missing_fields(priority_order)
            ) == 0
        )

    # =====================================================
    # MERGE NEWLY EXTRACTED PROFILE
    # =====================================================

    def merge_extracted(
        self,
        extracted: "StudentProfile"
    ) -> None:
        """
        Merge extracted profile into existing profile.
        Prevent accidental overwrites.
        """

        for field in self.model_fields:

            new_val = getattr(
                extracted,
                field
            )

            # Skip None
            if new_val is None:
                continue

            # =================================================
            # LIST FIELDS
            # =================================================

            if isinstance(new_val, list):

                if not new_val:
                    continue

                existing = getattr(
                    self,
                    field
                ) or []

                existing_lower = [
                    (
                        x.lower()
                        if isinstance(x, str)
                        else x
                    )
                    for x in existing
                ]

                for item in new_val:

                    if isinstance(item, str):

                        if (
                            item.lower()
                            not in existing_lower
                        ):
                            existing.append(item)
                            existing_lower.append(
                                item.lower()
                            )

                    else:

                        if item not in existing:
                            existing.append(item)

                setattr(
                    self,
                    field,
                    existing
                )

            # =================================================
            # HACKATHON PARTICIPATION
            # =================================================

            elif field == "hackathons_participated":

                existing_val = getattr(
                    self,
                    field
                )

                if (
                    existing_val is not None
                    and isinstance(new_val, int)
                    and new_val < existing_val
                ):
                    continue

                setattr(
                    self,
                    field,
                    new_val
                )

            # =================================================
            # HACKATHON WINS
            # =================================================

            elif field == "hackathons_won":

                existing_val = getattr(
                    self,
                    field
                )

                if (
                    existing_val is not None
                    and isinstance(new_val, int)
                    and new_val < existing_val
                ):
                    continue

                setattr(
                    self,
                    field,
                    new_val
                )

            # =================================================
            # NORMAL FIELDS
            # =================================================

            else:

                if (
                    isinstance(new_val, str)
                    and not new_val.strip()
                ):
                    continue

                setattr(
                    self,
                    field,
                    new_val
                )


# =========================================================
# CHAT API MODELS
# =========================================================

class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    profile: StudentProfile
    missing_fields: List[str]
    profile_complete: bool = False


# =========================================================
# RESET API
# =========================================================

class ResetRequest(BaseModel):
    session_id: str


class ResetResponse(BaseModel):
    message: str


# =========================================================
# LANGGRAPH STATE
# =========================================================

class GraphState(BaseModel):

    # Session
    session_id: str

    # Current user message
    user_message: str = ""

    # Detected intent
    user_intent: str = "answer"

    # Conversation tracking
    last_field_asked: Optional[str] = None
    next_field: Optional[str] = None

    # Chat history
    history: Annotated[
        List[dict],
        operator.add
    ] = Field(default_factory=list)

    # Student profile
    profile: StudentProfile = Field(
        default_factory=StudentProfile
    )

    # Missing fields
    missing_fields: List[str] = Field(
        default_factory=list
    )

    # Extraction debug
    extracted_profile: Optional[
        Dict[str, Any]
    ] = Field(default=None)

    # =====================================================
    # RESUME FLOW
    # =====================================================

    # Uploaded resume path
    resume_path: Optional[str] = None

    # Resume analysis output
    resume_result: Optional[str] = None

    # =====================================================
    # TOOL VERIFICATION OUTPUTS
    # =====================================================

    github_result: Optional[str] = None
    leetcode_result: Optional[str] = None

    # =====================================================
    # BOT OUTPUTS
    # =====================================================

    bot_reply: str = ""

    # Final placement report
    final_analysis: str = ""

    # =====================================================
    # FLOW FLAGS
    # =====================================================

    profile_complete: bool = False
    verification_done: bool = False

    # =====================================================
    # PYDANTIC CONFIG
    # =====================================================

    class Config:
        arbitrary_types_allowed = True