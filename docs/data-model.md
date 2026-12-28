# Data model

Users own analysis records, and each record can have label corrections.

```mermaid
erDiagram
    users ||--o{ analysis_records : creates
    analysis_records ||--o{ feedback : receives
    users {
        int id PK
        string email
        string password_hash
        string role
        datetime created_at
    }
    analysis_records {
        int id PK
        int user_id FK
        text input_text
        string predicted_intent
        float intent_confidence
        string sentiment
        float sentiment_confidence
        datetime created_at
    }
    feedback {
        int id PK
        int analysis_id FK
        string corrected_intent
        text comment
        datetime created_at
    }
```

[Back to README](../README.md)
