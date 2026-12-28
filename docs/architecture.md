# Architecture

The Streamlit app calls a FastAPI service, which runs the models locally.

```mermaid
flowchart LR
    U([User]) --> UI[Streamlit app]
    UI --> API[FastAPI<br/>token authentication]
    API --> AI[AI service]
    AI --> IC[Intent model<br/>DistilBERT or LinearSVC]
    AI --> VS[VADER sentiment]
    AI --> RT[FAISS retrieval]
    AI -.-> LLM[LLM API<br/>optional]
    API --> DB[(SQLite or PostgreSQL)]
    API --> RD[(Redis<br/>job queue)]
    RD --> W[Celery worker]
    W --> AI
    W --> DB
```

The API also exposes Prometheus metrics at `/metrics`.

[Back to README](../README.md)
