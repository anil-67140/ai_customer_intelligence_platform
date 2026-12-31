# Knowledge assistant

```mermaid
flowchart TD
  A[Question] --> B{Injection?}
  B -- yes --> R[Refuse]
  B -- no --> C{Cached similar question?}
  C -- yes --> Z[Answer]
  C -- no --> D[Rewrite query]
  D --> E[FAISS] --> G[Rank fusion]
  D --> F[BM25] --> G
  G --> H[Cross-encoder rerank] --> I[LLM with sources] --> Z
```

Cache and query rewriting are used only when an LLM key is set. An optional `category` filters sources.
