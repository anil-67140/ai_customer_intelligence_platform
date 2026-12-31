from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "InsightAI"
    database_url: str = "sqlite:///./data/insightai.db"
    secret_key: str = "development-only-change-me"
    access_token_minutes: int = 720
    hf_dataset_id: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    dataset_filename: str = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
    intent_model_path: str = "artifacts/intent_cpu/intent_pipeline.joblib"
    redis_url: str = "redis://localhost:6379/0"
    distilbert_path: str = "artifacts/distilbert"
    top_k: int = 3
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    fallback_model: str = ""
    fallback_api_key: str = ""
    rate_limit: str = "60/minute"
    min_similarity: float = 0.35
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-20b"
    max_upload_rows: int = 1000
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
