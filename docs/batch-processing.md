# Batch processing

Small files can be processed directly. Lists of texts can also run as background jobs.

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant Q as Redis
    participant W as Celery worker
    participant DB as Database
    rect rgb(240, 244, 255)
        Note over User,DB: CSV upload
        User->>API: POST /batch/analyze
        API->>API: Check size and columns, analyze rows
        API->>DB: Save records
        API-->>User: Results
    end
    rect rgb(244, 250, 240)
        Note over User,DB: Background job
        User->>API: POST /batch/jobs
        API->>Q: Queue job
        API-->>User: job_id
        Q->>W: Deliver job
        W->>DB: Analyze and save
        User->>API: GET /batch/jobs/{job_id}
        API->>Q: Read status
        API-->>User: Status
    end
```

Paths are relative to `/api/v1`. Limits are 1,000 rows, and 5 MB for CSV files.

[Back to README](../README.md)
