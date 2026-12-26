# InsightAI — Customer Intelligence Platform

A student-built, CPU-first AI engineering portfolio project. It combines classical NLP, a Hugging Face dataset, FastAPI, SQL database persistence, authentication, batch processing, retrieval, analytics and a Streamlit UI.

## Hardware target
Windows 10/11, 8 GB RAM, no NVIDIA GPU. Python 3.13 recommended. Train the initial model on CPU with a subset; use free Google Colab GPU for optional DistilBERT fine-tuning later.

## Stack
- Dataset: Bitext customer support dataset on Hugging Face (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`)
- Intent classifier: TF-IDF + LinearSVC (trained locally)
- Sentiment: VADER lexicon baseline (no GPU)
- Retrieval: Sentence Transformers + FAISS
- Answers: LLM with cited sources (set LLM_API_KEY in .env)
- Deploy: Docker Compose + PostgreSQL, GitHub Actions CI
- API: FastAPI + Pydantic
- Database: SQLite locally through SQLAlchemy (PostgreSQL can be configured later)
- UI: Streamlit
- Tests: Pytest

## Quick start (PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m ml.prepare_data
$env:TRAIN_LIMIT="8000"
python -m ml.train_intent_cpu
uvicorn backend.app.main:app --reload
```
Open `http://127.0.0.1:8000/docs`.

In a second terminal (activate the same environment):
```powershell
streamlit run frontend/streamlit_app.py
```
Register a user in the Streamlit sidebar and sign in. API analysis routes require a bearer token.

## Main features
1. Register/login with PBKDF2 password hashing and signed expiring bearer tokens.
2. Analyze a single message: intent, VADER sentiment and similar examples.
3. Batch analyze CSV (maximum 1,000 records and 5 MB per upload).
4. Retrieval-based support answer with source examples.
5. Per-user history and analytics.
6. Human correction feedback records.
7. Model status endpoint.

## API overview
- `POST /api/v1/auth/register`
- `POST /api/v1/auth/login`
- `GET /api/v1/auth/me`
- `POST /api/v1/analyze`
- `POST /api/v1/batch/analyze`
- `POST /api/v1/chat`
- `GET /api/v1/tickets`
- `GET /api/v1/analytics/overview`
- `POST /api/v1/tickets/{record_id}/feedback`
- `GET /api/v1/models/status`

Use `/docs` for interactive API documentation.

## Evaluation
The training script writes:
- accuracy
- macro F1
- weighted F1
- per-class precision/recall/F1
- train/test row counts

Do not report metrics until you have actually run the training script. Use a stratified train/test split and keep the test set out of training.

## Dataset note
The Bitext customer-support dataset is synthetic. It is useful for a reproducible portfolio demonstration but does not represent real-world customer distribution. Mention this limitation in your report and README. Review the dataset card and license before redistributing the dataset or derived artifacts.

## Important security / production limitations
This is a portfolio MVP, not a hardened production service. Before public deployment:
- Set a strong random `SECRET_KEY` in `.env`.
- Restrict CORS to the actual frontend origin.
- Add rate limiting, email verification, password reset and refresh-token rotation.
- Add Alembic migrations rather than relying on `create_all`.
- Use managed PostgreSQL and HTTPS.
- Add request-size limits, audit logging, monitoring and backups.
- Keep secrets out of Git.
- Review the Hugging Face dataset/model licenses.

## Optional next upgrades
- Fine-tune DistilBERT in free Colab and load the exported model for inference.
- Add Redis/Celery for long-running asynchronous batch jobs.
- Add pgvector and sentence-transformer embeddings.
- Add local Ollama generation only if laptop memory permits; the core app does not require it.
- Add CI workflow and deployment after local tests pass.

## Evaluate retrieval
```
python -m ml.evaluate_rag
```
## Run with Docker
Run the data and training steps first, then `docker compose up --build`.

## Train DistilBERT (free Colab GPU)
Open `notebooks/train_distilbert.ipynb` in Colab, select a T4 GPU, Run all, then unzip
`distilbert.zip` into `artifacts/` (so `artifacts/distilbert/config.json` exists). Restart the API.

## Extras
Background jobs: `POST /api/v1/batch/jobs` (needs Redis; use Docker Compose). Metrics: `/metrics`.
