# Message analysis

Each message gets an intent, a sentiment and up to three similar examples.

```mermaid
flowchart TD
    M([Customer message]) --> B{DistilBERT loaded?}
    B -->|Yes| D[DistilBERT intent<br/>with confidence]
    B -->|No| S[LinearSVC intent<br/>without confidence]
    M --> V[VADER sentiment<br/>positive, neutral or negative]
    M --> R[FAISS search<br/>top 3, similarity 0.35 or higher]
    D --> O([Result])
    S --> O
    V --> O
    R --> O
    O --> DB[(Saved to history)]
```

[Back to README](../README.md)
