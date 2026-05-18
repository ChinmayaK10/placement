"""
session_store.py - In-memory + DB-backed session store.
Keeps GraphState (including StudentProfile) alive across HTTP calls.
Falls back to DB persistence so session survives server restart.
"""

import threading
from typing import Dict, Optional
from sqlalchemy.orm import Session

from schemas import StudentProfile, GraphState
from models import ProfileRecord, SessionRecord


# ── Thread-safe in-memory store ──────────────────────────────────────────────
_lock = threading.Lock()
# Keyed by "{user_id}:{session_id}" to prevent data bleeding
_store: Dict[str, GraphState] = {}


def get_session(session_id: str, db: Session, user_id: str) -> GraphState:
    """
    Return existing GraphState for user_id + session_id, or create a fresh one.
    Strictly isolated by user_id.
    """
    cache_key = f"{user_id}:{session_id}"

    with _lock:
        if cache_key in _store:
            return _store[cache_key]

        # Try loading from DB strictly for this user
        record = db.query(ProfileRecord).filter(
            ProfileRecord.session_id == session_id,
            ProfileRecord.user_id == user_id
        ).first()

        if record:
            profile_dict = record.get_profile_dict()
            history = record.get_history()
            profile = StudentProfile(**profile_dict)
            state = GraphState(
                session_id=session_id,
                user_message="",
                history=history,
                profile=profile,
            )
        else:
            # Brand new session for this user (or unauthorized attempt to access someone else's)
            state = GraphState(session_id=session_id, user_message="")
            _persist_session(session_id, state, db, user_id=user_id)

        _store[cache_key] = state
        return state


def save_session(session_id: str, state: GraphState, db: Session, user_id: str) -> None:
    """Persist updated state to DB and update in-memory store for this user."""
    cache_key = f"{user_id}:{session_id}"
    with _lock:
        _store[cache_key] = state
        _persist_session(session_id, state, db, user_id=user_id)


def reset_session(session_id: str, db: Session, user_id: str) -> None:
    """Delete session from memory and DB for this specific user."""
    cache_key = f"{user_id}:{session_id}"
    with _lock:
        _store.pop(cache_key, None)
        db.query(ProfileRecord).filter(
            ProfileRecord.session_id == session_id,
            ProfileRecord.user_id == user_id
        ).delete()
        db.commit()


def _persist_session(session_id: str, state, db: Session, user_id: str):
    """Internal — write state to DB. Strictly enforces user_id."""
    record = db.query(ProfileRecord).filter(
        ProfileRecord.session_id == session_id,
        ProfileRecord.user_id == user_id
    ).first()

    if record is None:
        record = ProfileRecord(session_id=session_id, user_id=user_id)
        db.add(record)

    # Handle both GraphState object and plain dict
    if isinstance(state, dict):
        profile_data = state.get("profile", {})
        if isinstance(profile_data, StudentProfile):
            record.set_profile_dict(profile_data.model_dump())
        elif isinstance(profile_data, dict):
            record.set_profile_dict(profile_data)
        else:
            record.set_profile_dict({})
        record.set_history(state.get("history", []))
        record.is_complete = 1 if state.get("profile_complete", False) else 0
    else:
        # It's a proper GraphState object
        record.set_profile_dict(state.profile.model_dump())
        record.set_history(state.history)
        record.is_complete = 1 if state.profile_complete else 0

    db.commit()