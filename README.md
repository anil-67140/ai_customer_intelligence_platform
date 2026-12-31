# InsightAI: Customer Intelligence Platform

[![CI](https://github.com/anil-67140/ai_customer_intelligence_platform/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/ai_customer_intelligence_platform/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

InsightAI analyzes customer support messages. It detects the intent, scores the sentiment, finds similar past messages, answers support questions with sources and shows analytics for each user.

## Features

- **Intent classification:** 27 intents, with a fine-tuned DistilBERT or a CPU-only TF-IDF + LinearSVC model
- **Sentiment analysis:** VADER lexicon baseline
- **Knowledge assistant:** dense retrieval with FAISS (hybrid BM25 and cross-encoder reranking available for comparison), category filter, query rewriting and cited answers
- **Reliability and safety:** retries, timeout, fallback model, rate limiting, pattern-based prompt injection check, semantic cache
- **Evaluation and monitoring:** retrieval comparison, Ragas, Langfuse tracing, drift report, load test
- **Batch processing:** CSV upload up to 1,000 rows, or background jobs with Celery and Redis
- **Accounts and history:** hashed passwords, signed tokens, per-user records and label corrections
- **Interfaces:** FastAPI REST API and Streamlit app
- **Operations:** Docker Compose with PostgreSQL, Prometheus metrics, request logging, GitHub Actions

## How it works

```mermaid
flowchart LR
  Q[Question] --> S[Safety and cache] --> H[Dense search] --> L[LLM with fallback] --> A[Cited answer]
  L -.traces.-> F[Langfuse]
```

More diagrams: [architecture](docs/architecture.md), [knowledge assistant](docs/knowledge-assistant.md).

## Results

### Retrieval strategies

Measured on 29 hand-written hard questions. A hit means a retrieved message has the same intent. Latency is from one local Windows run.

| Strategy | hit@3 | MRR | NDCG@3 | Latency |
|---|---|---|---|---|
| **Dense (default)** | **0.759** | **0.759** | **0.724** | **45 ms** |
| Hybrid (dense + BM25) | 0.759 | 0.718 | 0.649 | 150 ms |
| Hybrid + reranking | 0.621 | 0.621 | 0.594 | 376 ms |

Dense search scored as well as or better than the others and was fastest, so it is the default. The test set is small (one question is about 3 points), so treat the differences as indicative.

### Intent classification

DistilBERT and the TF-IDF baseline, compared on the same held-out 20% test split:

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + LinearSVC | 99.27% | 99.19% |
| DistilBERT (fine-tuned) | 99.68% | 99.63% |

Earlier dense-only retrieval on 500 test messages (a hit means the same intent): **hit@1 98.6%**, **hit@3 99.6%**.

The Bitext dataset is synthetic, so these scores are much higher than you should expect on real customer messages. The simple baseline is already very close to DistilBERT. See [model results](docs/model-results.md).

## Documentation

| Page | What it covers |
|---|---|
| [Architecture](docs/architecture.md) | Components and how they connect |
| [Message analysis](docs/message-analysis.md) | How one message is processed |
| [Knowledge assistant](docs/knowledge-assistant.md) | Retrieval and answering |
| [Batch processing](docs/batch-processing.md) | CSV upload and background jobs |
| [Training pipeline](docs/training-pipeline.md) | Data preparation and training |
| [Data model](docs/data-model.md) | Database tables |
| [Model results](docs/model-results.md) | Metrics and charts |

## Tech stack

| Area | Tools |
|---|---|
| ML and NLP | scikit-learn, Hugging Face Transformers, VADER |
| Retrieval | Sentence Transformers, FAISS, BM25, cross-encoder |
| LLM and observability | LiteLLM, Langfuse |
| Evaluation and testing | Ragas, Evidently, Locust |
| Backend | FastAPI, Pydantic, SQLAlchemy, Celery |
| Storage | SQLite or PostgreSQL, Redis |
| UI | Streamlit |
| Tooling | pytest, Docker, GitHub Actions |

## Quick start

Requires Python 3.13. Runs on a CPU with 8 GB RAM.

```bash
git clone https://github.com/anil-67140/ai_customer_intelligence_platform.git
cd ai_customer_intelligence_platform
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # set SECRET_KEY
python -m ml.prepare_data          # download the dataset
python -m ml.train_intent_cpu      # train the CPU model
uvicorn backend.app.main:app
```

In a second terminal, with the environment activated:

```bash
streamlit run frontend/streamlit_app.py
```

Register in the sidebar, then sign in. API docs are at <http://127.0.0.1:8000/docs>. Set `LLM_API_KEY` in `.env` for generated answers; without it, the closest stored response is returned.

### Docker

Run the data and training steps first, then `docker compose up --build`.

### DistilBERT (optional)

Run `notebooks/insightai_colab.ipynb` in Google Colab with a T4 GPU. It saves the model to `insightai/distilbert` in your Google Drive. Copy those files into `artifacts/distilbert/` and restart the API. The model weights are not stored in this repository.

## API

All `/api/v1` routes except register and login need a bearer token.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/auth/register`, `/api/v1/auth/login` | Create an account, get a token |
| GET | `/api/v1/auth/me` | Current user |
| POST | `/api/v1/analyze` | Analyze one message |
| POST | `/api/v1/chat` | Ask the knowledge assistant |
| POST | `/api/v1/batch/analyze` | Analyze a CSV file |
| POST, GET | `/api/v1/batch/jobs` (`/{job_id}` to check) | Background batch (needs Redis) |
| GET | `/api/v1/tickets` | Analysis history |
| POST | `/api/v1/tickets/{record_id}/feedback` | Correct a label |
| GET | `/api/v1/analytics/overview` | Intent and sentiment counts |
| GET | `/api/v1/models/status` | Loaded models |
| GET | `/health`, `/metrics` | Health and Prometheus metrics (no token) |

## Tests

```bash
pytest
python -m ml.evaluate_rag            # dense vs hybrid vs rerank: hit@3, MRR, NDCG, latency
```

Extra tools (use a separate environment if versions clash):

```bash
pip install -r requirements-eval.txt
python -m ml.evaluate_rag --answers   # Ragas; add --model NAME to compare models
python -m ml.drift                    # drift report
locust -H http://127.0.0.1:8000       # load test
```

The hard questions in `eval/questions.csv` are a small hand-written set.

## Project structure

```
backend/app/    API, services, database, worker
frontend/       Streamlit app
ml/             data preparation, training, evaluation
notebooks/      DistilBERT training in Colab
artifacts/      models, figures and reports
eval/           hand-written retrieval questions
tests/          tests
docs/           diagrams and results
```

## Limitations

- Portfolio MVP, not a hardened production service
- No email verification or password reset; the rate limit is per IP and kept in memory
- Stored responses can contain unfilled placeholders such as `{{Order Number}}`
- Sentiment is a lexicon baseline and has not been evaluated on this data
- Model confidence is not calibrated in the app; LinearSVC gives none
- Change the default database password and `SECRET_KEY` before any deployment

## Data

[Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (synthetic). Check its license before redistributing the data or files derived from it.
