import io, csv, json
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session
from sqlalchemy import desc, func
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisRecord, Feedback, User
from backend.app.schemas.requests import (AnalyzeRequest, ChatRequest, RegisterRequest,
    LoginRequest, TokenResponse, FeedbackRequest, UserResponse)
from backend.app.services.ai_service import ai_service
from backend.app.core.security import hash_password, verify_password, create_access_token, get_current_user
from backend.app.core.config import settings
from backend.app.worker import analyze_batch

router = APIRouter(prefix="/api/v1")

@router.post("/auth/register", response_model=UserResponse, status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = payload.email.lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=email, password_hash=hash_password(payload.password), role="analyst")
    db.add(user); db.commit(); db.refresh(user)
    return user

@router.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(401, "Incorrect email or password")
    return {"access_token": create_access_token(user), "token_type": "bearer"}

@router.get("/auth/me", response_model=UserResponse)
def me(user: User = Depends(get_current_user)):
    return user

@router.post("/analyze")
def analyze(payload: AnalyzeRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    result = ai_service.analyze(payload.text)
    row = AnalysisRecord(user_id=user.id, input_text=payload.text, predicted_intent=result["intent"],
        intent_confidence=result["intent_confidence"] or 0.0, sentiment=result["sentiment"],
        sentiment_confidence=result["sentiment_confidence"])
    db.add(row); db.commit(); db.refresh(row)
    return {"record_id": row.id, **result}

@router.post("/chat")
def chat(payload: ChatRequest, user: User = Depends(get_current_user)):
    return ai_service.answer(payload.question, payload.category, user.id)

@router.post("/batch/analyze")
async def batch_analyze(file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file")
    raw = await file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(413, "CSV must be smaller than 5 MB")
    try:
        import pandas as pd
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not read CSV. Please upload a valid UTF-8 CSV.")
    text_col = next((c for c in ("text", "instruction", "message", "review") if c in frame.columns), None)
    if text_col is None:
        raise HTTPException(400, "CSV needs a text, instruction, message, or review column")
    frame = frame[[text_col]].dropna().head(settings.max_upload_rows)
    results = []
    for value in frame[text_col].astype(str):
        result = ai_service.analyze(value)
        row = AnalysisRecord(user_id=user.id, input_text=value, predicted_intent=result["intent"],
            intent_confidence=result["intent_confidence"] or 0.0, sentiment=result["sentiment"],
            sentiment_confidence=result["sentiment_confidence"])
        db.add(row); db.flush()
        results.append({"record_id": row.id, "text": value, "intent": result["intent"], "sentiment": result["sentiment"]})
    db.commit()
    return {"processed": len(results), "max_rows": settings.max_upload_rows, "results": results}

@router.get("/tickets")
def tickets(limit: int = 50, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = db.query(AnalysisRecord).filter(AnalysisRecord.user_id == user.id).order_by(desc(AnalysisRecord.created_at)).limit(min(max(limit,1),200)).all()
    return [{"id": x.id, "text": x.input_text, "intent": x.predicted_intent, "sentiment": x.sentiment, "created_at": x.created_at.isoformat()} for x in rows]

@router.get("/analytics/overview")
def overview(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    query = db.query(AnalysisRecord).filter(AnalysisRecord.user_id == user.id)
    total = query.count()
    intents = db.query(AnalysisRecord.predicted_intent, func.count(AnalysisRecord.id)).filter(AnalysisRecord.user_id == user.id).group_by(AnalysisRecord.predicted_intent).all()
    sentiments = db.query(AnalysisRecord.sentiment, func.count(AnalysisRecord.id)).filter(AnalysisRecord.user_id == user.id).group_by(AnalysisRecord.sentiment).all()
    return {"total_analyzed": total, "intents": dict(intents), "sentiments": dict(sentiments)}

@router.post("/tickets/{record_id}/feedback", status_code=201)
def feedback(record_id: int, payload: FeedbackRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id, AnalysisRecord.user_id == user.id).first()
    if record is None:
        raise HTTPException(404, "Analysis record not found")
    item = Feedback(analysis_id=record.id, corrected_intent=payload.corrected_intent, comment=payload.comment)
    db.add(item); db.commit(); db.refresh(item)
    return {"feedback_id": item.id, "status": "saved"}

@router.get("/models/status")
def model_status():
    meta = Path(settings.distilbert_path) / "metrics.json"
    return {"distilbert": json.loads(meta.read_text()) if meta.exists() else None,
            "intent_model_loaded": ai_service.intent_model is not None,
            "retrieval_index_loaded": ai_service.retriever is not None,
            "retrieval_examples": len(ai_service.examples),
            "sentiment_model": "VADER lexicon baseline"}

@router.post("/batch/jobs", status_code=202)
def create_job(texts: list[str], user: User = Depends(get_current_user)):
    if not texts or len(texts) > settings.max_upload_rows or any(len(t) > 10000 for t in texts):
        raise HTTPException(400, "Send 1 to 1000 texts, each under 10,000 characters")
    return {"job_id": analyze_batch.delay(user.id, texts).id}

@router.get("/batch/jobs/{job_id}")
def job_status(job_id: str, user: User = Depends(get_current_user)):
    job = analyze_batch.AsyncResult(job_id)
    if not job.successful():
        return {"status": job.state}
    if job.result["user_id"] != user.id:
        raise HTTPException(404, "Job not found")
    return {"status": job.state, "processed": job.result["processed"]}
