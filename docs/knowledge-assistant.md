# Knowledge assistant

How `POST /api/v1/chat` answers a support question.

```mermaid
flowchart TD
    A([Question, optional category]) --> B{Injection pattern?}
    B -->|Yes| R([Refuse])
    B -->|No| K{LLM key set?}
    K -->|No| D
    K -->|Yes| C{Similar question in Redis cache?}
    C -->|Yes| Z([Cached answer])
    C -->|No| W[Rewrite as a search query]
    W --> D[FAISS dense search<br/>top 3, similarity 0.35 or higher]
    D --> S{Any source?}
    S -->|No| E([Escalate to a human])
    S -->|Yes| G{LLM answer available?}
    G -->|Yes| AN([Answer with sources])
    G -->|No key or call failed| ST([Closest stored response])
    AN --> P[(Cache for 1 hour)]
```

The LLM call goes through LiteLLM with a 30 second timeout, 2 retries and an optional fallback model.

## Retrieval strategies compared

The live path uses dense search. Hybrid search and reranking are implemented in the retriever and are used by `ml/evaluate_rag.py` for comparison.

```mermaid
flowchart LR
    Q([Test question]) --> DE[Dense: FAISS]
    Q --> BM[BM25]
    DE --> RF[Hybrid: reciprocal rank fusion]
    BM --> RF
    RF --> CE[Rerank: cross-encoder]
    DE --> M["hit@3, MRR, NDCG, latency"]
    RF --> M
    CE --> M
```

Results are in the [README](../README.md#retrieval-strategies).

[Back to README](../README.md)
