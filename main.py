import os
import sys
import uuid
import shutil
import asyncio

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from models import init_db, get_db, User
from auth import router as auth_router, get_current_user

from session_store import get_session, save_session, reset_session
from graph import placement_graph
from schemas import GraphState, StudentProfile

from tools.github_tool import analyze_github
from tools.leetcode_tool import analyze_leetcode
from tools.resume_tool import analyze_resume, analyze_resume_structured, analyze_resume_deep


UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


app = FastAPI(
    title="RealityCheck AI",
    description="AI-powered placement readiness chatbot using Groq",
    version="2.0.0",
)

app.include_router(auth_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    profile: dict
    missing_fields: list[str]
    profile_complete: bool


class ResetRequest(BaseModel):
    session_id: str


@app.on_event("startup")
def startup_event():
    init_db()
    print("\n===================================")
    print("[OK] RealityCheck AI started.")
    print("LLM: Groq llama-3.3-70b-versatile")
    print("===================================\n")


@app.get("/")
def root():
    return {"message": "RealityCheck AI Backend Running"}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "llm": "groq",
        "model": "llama-3.3-70b-versatile",
    }


@app.get("/sessions")
def get_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from models import ProfileRecord
    records = db.query(ProfileRecord).filter(
        ProfileRecord.user_id == current_user.id
    ).order_by(ProfileRecord.updated_at.desc()).all()

    return [
        {
            "session_id": r.session_id,
            "title": r.title or "New Chat",
            "is_complete": bool(r.is_complete),
            "updated_at": r.updated_at,
        }
        for r in records
    ]


@app.get("/session/{session_id}")
def get_single_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    state = get_session(session_id, db, current_user.id)

    return {
        "session_id": session_id,
        "messages": state.history,
        "profile": state.profile.model_dump(),
        "missing_fields": state.missing_fields,
        "profile_complete": state.profile_complete,
        "final_analysis": state.final_analysis,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = request.session_id or str(uuid.uuid4())
    user_id = current_user.id

    state = get_session(session_id, db, user_id)
    state.user_message = request.message.strip()

    try:
        result = placement_graph.invoke(state)

        if isinstance(result, dict):
            result_state = GraphState(**result)
        else:
            result_state = result

    except Exception as e:
        print(f"[Graph Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))

    save_session(session_id, result_state, db, user_id)

    return ChatResponse(
        session_id=session_id,
        reply=result_state.bot_reply,
        profile=result_state.profile.model_dump(),
        missing_fields=result_state.missing_fields,
        profile_complete=result_state.profile_complete,
    )


@app.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    allowed_ext = [".pdf", ".png", ".jpg", ".jpeg", ".webp"]
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed_ext:
        raise HTTPException(
            status_code=400,
            detail="Only PDF or image resumes are allowed.",
        )

    user_id = current_user.id

    safe_filename = f"{user_id}_{session_id}_{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    state = get_session(session_id, db, user_id)
    state.resume_path = file_path

    resume_result = analyze_resume(
        profile=state.profile,
        resume_path=file_path,
    )

    state.resume_result = resume_result

    save_session(session_id, state, db, user_id)

    return {
        "status": "success",
        "session_id": session_id,
        "resume_path": file_path,
        "resume_result": resume_result,
    }


@app.post("/reset-session")
def reset_session_endpoint(
    request: ResetRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    user_id = current_user.id
    reset_session(request.session_id, db, user_id)
    return {"message": "Session reset successfully."}


@app.get("/test-github")
def test_github(url: str):
    profile = StudentProfile(github_url=url)
    result = analyze_github(profile)
    return {"result": result}


@app.get("/test-leetcode")
def test_leetcode(url: str):
    profile = StudentProfile(leetcode_url=url)
    result = analyze_leetcode(profile)
    return {"result": result}


@app.post("/test-resume")
async def test_resume(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in [".pdf", ".png", ".jpg", ".jpeg", ".webp"]:
        raise HTTPException(status_code=400, detail="Only PDF or image files allowed.")

    safe_filename = f"test_{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    profile = StudentProfile()
    result = analyze_resume(profile, file_path)

    return {"result": result}


@app.post("/ats-analyze")
async def ats_analyze(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Full ATS + LLM deep resume analysis.
    Both keyword and LLM analyses run in PARALLEL for speed.
    """
    allowed_ext = [".pdf", ".png", ".jpg", ".jpeg", ".webp"]
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed_ext:
        raise HTTPException(status_code=400, detail="Only PDF or image resumes are accepted.")

    safe_filename = f"ats_{current_user.id}_{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # ── Run both analyses in PARALLEL ─────────────────────────────────────────
    keyword_result, deep_result = await asyncio.gather(
        asyncio.to_thread(analyze_resume_structured, file_path),
        asyncio.to_thread(analyze_resume_deep, file_path),
    )

    if not keyword_result.get("success"):
        raise HTTPException(status_code=422, detail=keyword_result.get("error", "Text extraction failed."))

    # ── Merge results ──────────────────────────────────────────────────────────
    merged = {
        **keyword_result,
        "file_name": file.filename,
        "deep": deep_result,
    }

    if deep_result.get("success"):
        merged["placement_score"]       = deep_result.get("placement_score", keyword_result["ats_score"])
        merged["placement_label"]       = deep_result.get("placement_label", keyword_result["quality_label"])
        merged["summary"]               = deep_result.get("summary", keyword_result["quality_text"])
        merged["skills_detected"]       = deep_result.get("skills_detected", [])
        merged["target_role_inferred"]  = deep_result.get("target_role_inferred")
        merged["experience_level"]      = deep_result.get("experience_level", "Fresher")
        merged["company_fit"]           = deep_result.get("company_fit", [])
        merged["roadmap"]               = deep_result.get("roadmap", [])
        merged["ats_keywords_missing"]  = deep_result.get("ats_keywords_missing", [])
        merged["ats_keywords_present"]  = deep_result.get("ats_keywords_present", [])
        merged["llm_strengths"]         = deep_result.get("strengths", [])
        merged["llm_gaps"]              = deep_result.get("gaps", [])
    else:
        print(f"[ATS] LLM deep analysis failed: {deep_result.get('error')}")

    return merged


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8001,
        reload=True,
    )