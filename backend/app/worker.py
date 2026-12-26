"""Celery worker for background batch analysis."""
from celery import Celery
from backend.app.core.config import settings
from backend.app.db.database import SessionLocal
from backend.app.db.models import AnalysisRecord

celery = Celery("insightai", broker=settings.redis_url, backend=settings.redis_url)

@celery.task
def analyze_batch(user_id: int, texts: list[str]):
    from backend.app.services.ai_service import ai_service
    with SessionLocal() as db:
        for text in texts:
            r = ai_service.analyze(text)
            db.add(AnalysisRecord(user_id=user_id, input_text=text, predicted_intent=r["intent"],
                intent_confidence=r["intent_confidence"] or 0.0, sentiment=r["sentiment"],
                sentiment_confidence=r["sentiment_confidence"]))
        db.commit()
    return {"user_id": user_id, "processed": len(texts)}
