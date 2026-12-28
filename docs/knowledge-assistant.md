# Knowledge assistant

The assistant answers from stored support responses. It escalates when nothing similar is found.

```mermaid
flowchart TD
    Q([Question]) --> E[Embed with all-MiniLM-L6-v2]
    E --> F[FAISS search over past messages]
    F --> S{Any match at<br/>0.35 or higher?}
    S -->|No| H([Escalate to a human])
    S -->|Yes| K{LLM key set?}
    K -->|No| T([Return the closest<br/>stored response])
    K -->|Yes| L[LLM answers from<br/>numbered sources]
    L -->|Success| A([Answer with sources])
    L -->|Call fails| T
```

[Back to README](../README.md)
