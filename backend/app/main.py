from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.db.database import Base, engine
from backend.app.db import models  # noqa
from backend.app.api.routes import router

Base.metadata.create_all(bind=engine)
app = FastAPI(title=settings.app_name, version="1.0.0",
    description="CPU-first customer intelligence API: intent classification, sentiment, retrieval and analytics.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

@app.get("/")
def root():
    return {"service": settings.app_name, "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}

# Logging and monitoring
import logging, time, uuid
from prometheus_fastapi_instrumentator import Instrumentator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

@app.middleware("http")
async def log_requests(request, call_next):
    start, rid = time.perf_counter(), uuid.uuid4().hex[:8]
    response = await call_next(request)
    logging.info("id=%s %s %s status=%s ms=%.1f", rid, request.method, request.url.path,
                 response.status_code, (time.perf_counter() - start) * 1000)
    response.headers["X-Request-ID"] = rid
    return response

Instrumentator().instrument(app).expose(app)
