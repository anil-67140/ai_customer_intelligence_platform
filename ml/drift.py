"""Data and prediction drift: training data against messages users sent."""
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from backend.app.db.database import engine

def shape(text, intent):
    return pd.DataFrame({"words": text.str.split().str.len(), "intent": intent})

ref = pd.read_csv("data/bitext.csv")
now = pd.read_sql("select input_text, predicted_intent from analysis_records", engine)
if len(now) < 30:
    raise SystemExit("Analyze at least 30 messages first")
Report([DataDriftPreset()]).run(current_data=shape(now.input_text, now.predicted_intent),
    reference_data=shape(ref.instruction, ref.intent)).save_html("artifacts/reports/drift.html")
print("Saved artifacts/reports/drift.html")
