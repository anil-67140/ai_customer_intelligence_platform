# Architecture

The Streamlit app calls the FastAPI backend, which runs the local models and the knowledge assistant.

```mermaid
flowchart LR
    UI[Streamlit app] -->|REST + token| API[FastAPI<br/>auth and rate limit]
    API --> ML[Intent and sentiment]
    API --> RAG[Knowledge assistant]
    API --> DB[(SQLite / PostgreSQL)]
    API -->|background jobs| R[(Redis)]
    R --> W[Celery worker]
    W --> DB
    RAG <-->|semantic cache| R
    RAG --> LLM[LiteLLM<br/>main and fallback model]
    LLM -.->|traces, optional| LF[Langfuse]
    API -.->|/metrics| PR[Prometheus format]
```

[Back to README](../README.md)
