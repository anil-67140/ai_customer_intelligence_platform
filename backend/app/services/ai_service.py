from pathlib import Path
import joblib
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from backend.app.core.config import settings
from backend.app.services.rag import Retriever, generate, rewrite
from backend.app.services.safety import SemanticCache, is_injection

class AIService:
    """CPU-first local inference. No paid API or GPU is required."""
    def __init__(self):
        self.intent_model = None
        self.retriever = None
        self.examples = []
        self.sentiment = SentimentIntensityAnalyzer()
        self.bert = None
        self._load_bert()
        self._load_intent()
        self._load_retrieval()

    def _load_bert(self):
        path = Path(settings.distilbert_path)
        if (path / "model.safetensors").exists():
            from transformers import pipeline
            self.bert = pipeline("text-classification", model=str(path), tokenizer=str(path))

    def _load_intent(self):
        path = Path(settings.intent_model_path)
        if path.exists():
            try:
                self.intent_model = joblib.load(path)
            except Exception as exc:
                print(f"Intent model could not load: {exc}")

    def _load_retrieval(self):
        path = Path("data/bitext.csv")
        if not path.exists():
            return
        try:
            df = pd.read_csv(path).fillna("")
            required = {"instruction", "response", "intent", "category"}
            if not required.issubset(df.columns):
                return
            df = df.head(30000)
            self.examples = df[["instruction", "response", "intent", "category"]].to_dict("records")
            self.retriever = Retriever(df["instruction"].astype(str).tolist(), "artifacts/index")
        except Exception as exc:
            print(f"Retrieval index could not load: {exc}")

    def analyze(self, text: str):
        intent = "model_not_trained"
        if self.intent_model is not None:
            try:
                intent = str(self.intent_model.predict([text])[0])
            except Exception as exc:
                print(f"Intent prediction failed: {exc}")
        confidence = None
        if self.bert is not None:
            top = self.bert(text, truncation=True, max_length=128)[0]
            intent, confidence = top["label"], round(float(top["score"]), 4)
        scores = self.sentiment.polarity_scores(text)
        compound = scores["compound"]
        sentiment = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        sentiment_confidence = abs(compound)
        return {
            "intent": intent,
            "intent_confidence": confidence,
            "sentiment": sentiment,
            "sentiment_confidence": round(sentiment_confidence, 4),
            "sentiment_method": "VADER lexicon baseline",
            "similar_examples": self.search(text, 3),
            "confidence_note": "Confidence is a DistilBERT softmax score (not calibrated); LinearSVC gives none."
        }

    def search(self, text: str, k: int | None = None, category: str | None = None):
        if self.retriever is None:
            return []
        allowed = None
        if category:
            allowed = {i for i, e in enumerate(self.examples) if e["category"].lower() == category.lower()}
        hits = self.retriever.search(text, k or settings.top_k, allowed=allowed)
        return [{**self.examples[i], "similarity": round(s, 4)} for i, s in hits if s >= settings.min_similarity]

    def answer(self, question: str, category: str | None = None, user_id: int | None = None):
        if is_injection(question):
            return {"answer": "I can only help with customer support questions.", "sources": [], "generated": False}
        store = vector = None
        if self.retriever is not None and settings.llm_api_key:
            store, vector = SemanticCache(), self.retriever.embed([question])[0]
            key = f"answers:{user_id}:{(category or 'all').lower()}"
            if hit := store.get(key, vector):
                return hit
        sources = self.search(rewrite(question) if store else question, category=category)
        if not sources:
            return {"answer": "I could not find a relevant source. Escalating to a human agent.",
                    "sources": [], "generated": False}
        reply = generate(question, sources)
        result = {"answer": reply or sources[0]["response"], "sources": sources, "generated": bool(reply)}
        if store and reply:
            store.put(key, vector, result)
        return result

ai_service = AIService()
