"""Compare retrieval strategies on hard questions; --answers adds Ragas answer metrics."""
import argparse, json, math, time
from pathlib import Path
import pandas as pd
from backend.app.core.config import settings
from backend.app.services.rag import Retriever, generate

args = argparse.ArgumentParser()
args.add_argument("--answers", action="store_true")
args.add_argument("--model", default=settings.llm_model, help="model that writes the answers")
args.add_argument("--limit", type=int, default=10)
args = args.parse_args()
data = pd.read_csv("data/bitext.csv").fillna("").drop_duplicates("instruction").reset_index(drop=True)
tests = pd.read_csv("eval/questions.csv")
retriever = Retriever(data.instruction.tolist(), "artifacts/index")
report = {}
for mode in ("dense", "hybrid", "rerank"):
    rows = []
    for t in tests.itertuples():
        start = time.perf_counter()
        hits = retriever.search(t.question, 3, mode)
        ms = (time.perf_counter() - start) * 1000
        rel = [int(data.intent[i] == t.intent) for i, _ in hits]
        gain = sum(r / math.log2(n + 2) for n, r in enumerate(rel))
        ideal = sum(1 / math.log2(n + 2) for n in range(3))
        rows.append((max(rel, default=0), next((1 / (n + 1) for n, r in enumerate(rel) if r), 0), gain / ideal, ms))
    report[mode] = pd.DataFrame(rows, columns=["hit@3", "mrr", "ndcg@3", "latency_ms"]).mean().round(3).to_dict()
print(pd.DataFrame(report).T)

if args.answers:
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall

    class Local(Embeddings):
        def embed_documents(self, texts): return retriever.embed(texts).tolist()
        def embed_query(self, text): return self.embed_documents([text])[0]

    samples = []
    for t in tests.sample(args.limit, random_state=42).itertuples():
        sources = data.iloc[[i for i, _ in retriever.search(t.question, 3)]].to_dict("records")
        answer = generate(t.question, sources, args.model)
        if answer:
            samples.append({"user_input": t.question, "response": answer,
                "retrieved_contexts": [s["response"] for s in sources],
                "reference": data[data.intent == t.intent].response.iloc[0]})
    if not samples:
        raise SystemExit("No answers generated; check LLM_API_KEY")
    judge = LangchainLLMWrapper(ChatOpenAI(model=settings.llm_model, api_key=settings.llm_api_key,
                                           base_url=settings.llm_base_url, temperature=0))
    scores = evaluate(EvaluationDataset.from_list(samples), llm=judge,
        embeddings=LangchainEmbeddingsWrapper(Local()), run_config=RunConfig(max_workers=1, timeout=180),
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()])
    report["answers"] = {"model": args.model, **scores.to_pandas().mean(numeric_only=True).round(3).to_dict()}
    print(report["answers"])
Path("artifacts/reports").mkdir(parents=True, exist_ok=True)
Path("artifacts/reports/rag_eval.json").write_text(json.dumps(report, indent=2))
