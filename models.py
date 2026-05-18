"""
models.py - SQLAlchemy ORM models for persisting sessions and profiles.
Stores conversation history and profile snapshots in SQLite.
"""

from datetime import datetime
from sqlalchemy import Column, String, Float, Integer, Text, DateTime, ForeignKey, create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import json
import os

from config import settings

Base = declarative_base()
connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class User(Base):
    """Registered user account."""
    __tablename__ = "users"

    id = Column(String, primary_key=True, index=True)      # UUID
    email = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    profiles = relationship("ProfileRecord", back_populates="user")


class SessionRecord(Base):
    """Stores session metadata."""
    __tablename__ = "sessions"

    session_id = Column(String, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ProfileRecord(Base):
    """Stores student profile fields as JSON blob per session."""
    __tablename__ = "profiles"

    session_id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)  # linked user
    title = Column(String, default="New Chat")               # shown in sidebar
    profile_json = Column(Text, default="{}")                # JSON serialised StudentProfile
    history_json = Column(Text, default="[]")                # JSON serialised conversation history
    is_complete = Column(Integer, default=0)                 # 0 = incomplete, 1 = complete
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("User", back_populates="profiles")

    def get_profile_dict(self) -> dict:
        return json.loads(self.profile_json or "{}")

    def set_profile_dict(self, d: dict):
        self.profile_json = json.dumps(d)

    def get_history(self) -> list:
        return json.loads(self.history_json or "[]")

    def set_history(self, h: list):
        self.history_json = json.dumps(h)


def init_db():
    """Create all tables if they don't exist, then run any needed migrations."""
    Base.metadata.create_all(bind=engine)

    # Safe migrations — add columns that may be missing from old DB files
    with engine.connect() as conn:
        for sql in [
            "ALTER TABLE profiles ADD COLUMN user_id TEXT",
            "ALTER TABLE profiles ADD COLUMN title TEXT DEFAULT 'New Chat'",
        ]:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception:
                pass  # Column already exists — skip silently


def get_db():
    """FastAPI dependency — yields a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
