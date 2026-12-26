"""Retrieval evaluation on held-out questions: hit@3 and MRR (match = same intent)."""
import json
from pathlib import Path
import pandas as pd
from backend.app.services.rag import Retriever

df = pd.read_csv("data/bitext.csv").drop_duplicates("instruction")
test = df.sample(300, random_state=42)
train = df.drop(test.index)
retriever = Retriever(train["instruction"].astype(str).tolist())
intents = train["intent"].tolist()
ranks = []
for row in test.itertuples():
    found = [intents[i] for i, _ in retriever.search(str(row.instruction), 3)]
    ranks.append(found.index(row.intent) + 1 if row.intent in found else 0)
result = {"questions": len(ranks), "hit@3": sum(r > 0 for r in ranks) / len(ranks),
          "mrr@3": sum(1 / r for r in ranks if r) / len(ranks)}
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/rag_metrics.json").write_text(json.dumps(result, indent=2))
print(result)
