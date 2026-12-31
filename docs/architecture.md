# Architecture

```mermaid
flowchart LR
  UI[Streamlit] --> API[FastAPI: auth, rate limit]
  API --> ML[Intent and sentiment]
  API --> RAG[Knowledge assistant]
  API --> DB[(SQLite / PostgreSQL)]
  API --> Q[(Redis)] --> W[Celery worker] --> DB
  RAG --> Q
  RAG --> LLM[LiteLLM: main + fallback]
  LLM -.traces.-> LF[Langfuse]
```
