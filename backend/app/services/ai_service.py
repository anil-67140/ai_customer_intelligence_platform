from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from backend.app.core.config import settings

class AIService:
    """CPU-first local inference. No paid API or GPU is required."""
    def __init__(self):
        self.intent_model = None
        self.vectorizer = None
        self.matrix = None
        self.examples = []
        self.sentiment = SentimentIntensityAnalyzer()
        self._load_intent()
        self._load_retrieval()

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
            self.vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=30000, stop_words="english")
            self.matrix = self.vectorizer.fit_transform(df["instruction"].astype(str))
        except Exception as exc:
            print(f"Retrieval index could not load: {exc}")

    def analyze(self, text: str):
        intent = "model_not_trained"
        if self.intent_model is not None:
            try:
                intent = str(self.intent_model.predict([text])[0])
            except Exception as exc:
                print(f"Intent prediction failed: {exc}")
        scores = self.sentiment.polarity_scores(text)
        compound = scores["compound"]
        sentiment = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        sentiment_confidence = abs(compound)
        return {
            "intent": intent,
            "intent_confidence": None,
            "sentiment": sentiment,
            "sentiment_confidence": round(sentiment_confidence, 4),
            "sentiment_method": "VADER lexicon baseline",
            "similar_examples": self.search(text, 3),
            "confidence_note": "Intent confidence is omitted for LinearSVC because its decision margin is not a calibrated probability."
        }

    def search(self, text: str, k: int | None = None):
        if self.vectorizer is None or self.matrix is None:
            return []
        query = self.vectorizer.transform([text])
        scores = cosine_similarity(query, self.matrix).ravel()
        count = min(k or settings.top_k, len(scores))
        ids = scores.argsort()[-count:][::-1]
        return [{**self.examples[int(i)], "similarity": round(float(scores[i]), 4)} for i in ids if scores[i] > 0]

    def answer(self, question: str):
        sources = self.search(question)
        if not sources:
            return {"answer": "I could not find a sufficiently similar support example. Please rephrase or escalate to a human support agent.", "sources": [], "generated": False}
        return {
            "answer": sources[0]["response"],
            "sources": sources,
            "generated": False,
            "note": "This is retrieval-based: the response comes from a matching dataset example, not an LLM-generated answer."
        }

ai_service = AIService()
