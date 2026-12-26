from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "InsightAI"
    database_url: str = "sqlite:///./data/insightai.db"
    secret_key: str = "development-only-change-me"
    access_token_minutes: int = 720
    hf_dataset_id: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    dataset_filename: str = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
    intent_model_path: str = "artifacts/intent_cpu/intent_pipeline.joblib"
    top_k: int = 3
    max_upload_rows: int = 1000
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
