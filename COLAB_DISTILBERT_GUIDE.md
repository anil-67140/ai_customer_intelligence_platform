# Optional DistilBERT experiment in free Google Colab

The Windows laptop does not need PyTorch/Transformers for the core app. Run this optional experiment in Colab with a free GPU runtime if available.

1. Upload `data/bitext.csv` to Colab or download it from your Hugging Face dataset.
2. Install:
```python
!pip install -q transformers datasets evaluate accelerate scikit-learn pandas
```
3. Load CSV:
```python
import pandas as pd
df = pd.read_csv("/content/bitext.csv")[["instruction", "intent"]].dropna()
```
4. Convert intent labels to integer IDs, create stratified train/test splits, tokenize with `distilbert-base-uncased`, and fine-tune with `Trainer`.
5. Evaluate accuracy and macro-F1 on the held-out test set.
6. Save with `model.save_pretrained("/content/insightai-distilbert")` and `tokenizer.save_pretrained(...)`.
7. Download the model directory and document the Colab GPU/runtime used.

Memory-conscious settings: batch size 8, gradient accumulation 2, max sequence length 128, one epoch to start. If CUDA memory errors occur, use batch size 4 or max length 96. GPU availability on Colab's free tier is not guaranteed.

Do not overwrite or compare metrics against the CPU baseline unless both models use the same held-out test split.
