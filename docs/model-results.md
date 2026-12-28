# Model results

From the Colab run of version `20261226-0619`. The raw numbers are in [metrics.json](../artifacts/reports/metrics.json).

| Metric | TF-IDF + LinearSVC | DistilBERT |
|---|---|---|
| Accuracy | 99.27% | 99.68% |
| Macro precision | 99.22% | 99.61% |
| Macro recall | 99.17% | 99.66% |
| Macro F1 | 99.19% | 99.63% |
| Training time | 2.4 s | 206 s |

DistilBERT latency on a Colab GPU was 8.9 ms (median) and 24.4 ms (95th percentile). CPU latency was not measured. The dataset is synthetic, so treat the scores as optimistic.

## Confusion matrix

![Confusion matrix](../artifacts/figures/confusion_matrix.png)

## F1 per intent

![F1 per intent](../artifacts/figures/f1_per_intent.png)

## Training curves

![Training curves](../artifacts/figures/training_curves.png)

Wrong predictions are listed in [errors.csv](../artifacts/reports/errors.csv).

[Back to README](../README.md)
