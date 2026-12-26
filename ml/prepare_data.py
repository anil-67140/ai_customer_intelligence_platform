from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download
from backend.app.core.config import settings

def main():
    Path("data").mkdir(exist_ok=True)
    print(f"Downloading {settings.dataset_filename} from {settings.hf_dataset_id} ...")
    path = hf_hub_download(repo_id=settings.hf_dataset_id, filename=settings.dataset_filename, repo_type="dataset")
    df = pd.read_csv(path)
    required = ["instruction", "category", "intent", "response"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns {missing}; found {list(df.columns)}")
    df = df.dropna(subset=["instruction", "intent", "response"]).drop_duplicates(subset=["instruction"])
    df.to_csv("data/bitext.csv", index=False)
    print(f"Saved {len(df):,} rows to data/bitext.csv")
    print("Intent classes:", df["intent"].nunique())
    print(df["intent"].value_counts().head(10).to_string())

if __name__ == "__main__":
    main()
