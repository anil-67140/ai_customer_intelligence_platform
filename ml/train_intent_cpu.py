"""Train CPU-friendly TF-IDF + LinearSVC. Set TRAIN_LIMIT=8000 for first run."""
from pathlib import Path
import json, os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score

DATA = Path("data/bitext.csv")
OUT = Path("artifacts/intent_cpu")

def main():
    if not DATA.exists():
        raise FileNotFoundError("Run python -m ml.prepare_data first.")
    df = pd.read_csv(DATA).dropna(subset=["instruction", "intent"]).drop_duplicates("instruction")
    limit = int(os.getenv("TRAIN_LIMIT", "8000"))
    if limit and limit < len(df):
        df, _ = train_test_split(df, train_size=limit, random_state=42, stratify=df["intent"])
    X_train, X_test, y_train, y_test = train_test_split(
        df["instruction"].astype(str), df["intent"].astype(str), test_size=.2,
        random_state=42, stratify=df["intent"])
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=50000, sublinear_tf=True)),
        ("classifier", LinearSVC(C=1.0, class_weight="balanced"))
    ])
    print(f"Training {len(X_train):,} rows; evaluating {len(X_test):,} rows on CPU...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"accuracy": float(accuracy_score(y_test,pred)),
        "macro_f1": float(f1_score(y_test,pred,average="macro")),
        "weighted_f1": float(f1_score(y_test,pred,average="weighted")),
        "train_rows":len(X_train), "test_rows":len(X_test),
        "model":"TF-IDF word/bi-gram + LinearSVC",
        "classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0)}
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(model, OUT/"intent_pipeline.joblib", compress=3)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k!="classification_report"},indent=2))
    print("Saved artifacts to", OUT.resolve())

if __name__ == "__main__":
    main()
