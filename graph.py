"""
graph.py - LangGraph workflow for RealityCheck AI.
"""

import os
import sys
from typing import Literal

sys.path.insert(0, os.path.dirname(__file__))

from langgraph.graph import StateGraph, END

from schemas import GraphState, StudentProfile
from config import settings

from llm import (
    detect_intent,
    extract_profile_fields,
    force_fill_field,
    generate_question,
    generate_conversational_answer,
    generate_final_analysis,
)

from tools.github_tool import analyze_github
from tools.leetcode_tool import analyze_leetcode
from tools.resume_tool import analyze_resume


def node_detect_intent(state: GraphState) -> dict:
    intent = detect_intent(state.user_message)

    return {
        "history": [{"role": "user", "content": state.user_message}],
        "user_intent": intent,
    }


def node_answer_user_question(state: GraphState) -> dict:
    missing = state.profile.get_missing_fields(settings.FIELD_PRIORITY)
    next_field = missing[0] if missing else None

    reply = generate_conversational_answer(
        question=state.user_message,
        profile=state.profile,
        next_field=next_field or "nothing, the profile is complete",
    )

    return {
        "bot_reply": reply,
        "history": [{"role": "bot", "content": reply}],
        "missing_fields": missing,
        "next_field": next_field,
        "profile_complete": len(missing) == 0,
    }


def node_extract_profile_fields(state: GraphState) -> dict:
    extracted: StudentProfile = extract_profile_fields(
        message=state.user_message,
        existing_profile=state.profile,
    )

    return {
        "extracted_profile": extracted.model_dump()
    }


def node_update_profile_state(state: GraphState) -> dict:
    extracted_dict = state.extracted_profile or {}
    extracted = StudentProfile(**extracted_dict)

    merged_profile = state.profile.model_copy(deep=True)
    merged_profile.merge_extracted(extracted)

    if state.last_field_asked:
        field = state.last_field_asked
        field_val = getattr(merged_profile, field, None)

        still_empty = (
            field_val is None
            or field_val == []
            or field_val == ""
        )

        if still_empty:
            fallback = force_fill_field(
                field,
                state.user_message,
                merged_profile,
            )

            merged_profile.merge_extracted(fallback)
            print(f"[Graph] Force-filled '{field}' from raw message.")

    missing = merged_profile.get_missing_fields(settings.FIELD_PRIORITY)
    complete = len(missing) == 0

    return {
        "profile": merged_profile,
        "missing_fields": missing,
        "profile_complete": complete,
    }


def node_decide_next_field(state: GraphState) -> dict:
    if state.profile_complete or not state.missing_fields:
        return {"next_field": None}

    return {
        "next_field": state.missing_fields[0]
    }


def node_generate_bot_response(state: GraphState) -> dict:
    if state.profile_complete or state.next_field is None:
        reply = (
            "Great, I have enough details now. I’ll verify your GitHub, "
            "LeetCode, and resume evidence before generating your placement "
            "readiness report. <PROFILE_READY>"
        )

        asked = None

    else:
        reply = generate_question(
            next_field=state.next_field,
            profile=state.profile,
            history=state.history,
        )

        asked = state.next_field

    return {
        "bot_reply": reply,
        "history": [{"role": "bot", "content": reply}],
        "last_field_asked": asked,
    }


def node_verification_stage(state: GraphState) -> dict:
    github_result = analyze_github(state.profile)
    leetcode_result = analyze_leetcode(state.profile)

    if state.resume_result:
        resume_result = state.resume_result
    else:
        resume_result = analyze_resume(
            profile=state.profile,
            resume_path=state.resume_path,
        )

    return {
        "github_result": github_result,
        "leetcode_result": leetcode_result,
        "resume_result": resume_result,
        "verification_done": True,
    }


def node_final_analysis(state: GraphState) -> dict:
    analysis = generate_final_analysis(
        profile=state.profile,
        github_result=state.github_result or "GitHub not verified.",
        leetcode_result=state.leetcode_result or "LeetCode not verified.",
        resume_result=state.resume_result or "Resume not verified.",
        rag_context="",
    )

    return {
        "final_analysis": analysis,
        "bot_reply": analysis,
        "history": [{"role": "bot", "content": analysis}],
    }


def route_after_intent(
    state: GraphState,
) -> Literal["answer_user_question", "extract_profile_fields"]:
    if state.user_intent == "question":
        return "answer_user_question"

    return "extract_profile_fields"


def route_after_decide(
    state: GraphState,
) -> Literal["generate_bot_response", "verification_stage"]:
    if state.profile_complete:
        return "verification_stage"

    return "generate_bot_response"


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("detect_intent", node_detect_intent)
    graph.add_node("answer_user_question", node_answer_user_question)
    graph.add_node("extract_profile_fields", node_extract_profile_fields)
    graph.add_node("update_profile_state", node_update_profile_state)
    graph.add_node("decide_next_field", node_decide_next_field)
    graph.add_node("generate_bot_response", node_generate_bot_response)
    graph.add_node("verification_stage", node_verification_stage)
    graph.add_node("final_analysis", node_final_analysis)

    graph.set_entry_point("detect_intent")

    graph.add_conditional_edges(
        "detect_intent",
        route_after_intent,
        {
            "answer_user_question": "answer_user_question",
            "extract_profile_fields": "extract_profile_fields",
        },
    )

    graph.add_edge("answer_user_question", END)

    graph.add_edge("extract_profile_fields", "update_profile_state")
    graph.add_edge("update_profile_state", "decide_next_field")

    graph.add_conditional_edges(
        "decide_next_field",
        route_after_decide,
        {
            "generate_bot_response": "generate_bot_response",
            "verification_stage": "verification_stage",
        },
    )

    graph.add_edge("generate_bot_response", END)
    graph.add_edge("verification_stage", "final_analysis")
    graph.add_edge("final_analysis", END)

    return graph.compile()


placement_graph = build_graph()