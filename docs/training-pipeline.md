# Training pipeline

The Colab notebook compares a TF-IDF baseline with DistilBERT on the same split. A separate script trains the CPU model used locally.

```mermaid
flowchart TD
    D[Bitext dataset<br/>26,872 rows] --> C[Remove missing and duplicate messages<br/>24,635 rows]
    C --> SP[Stratified split<br/>train, validation, 20% test]
    SP --> B[TF-IDF + LinearSVC baseline]
    SP --> BT[DistilBERT, 3 epochs]
    B --> EV[Test metrics and charts]
    BT --> EV
    BT --> M[Saved model]
    C --> CPU[Local script<br/>8,000 rows by default]
    CPU --> P[intent_pipeline.joblib]
```

[Back to README](../README.md)
