"""Application configuration — no external API keys required for core operation."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Job Trend Analyzer"
    model_version: str = "2.0.0"

    # Paths
    database_path: str = "./data/app.db"
    model_path: str = "./models/matcher.joblib"
    dataset_path: str = "./data/jobs.csv"
    best_params_path: str = "./models/best_params.json"
    model_experiments_dir: str = "./experiments"
    skill_dictionary_path: str = "./data/dictionaries/skills.json"

    # NLP
    spacy_model: str = "en_core_web_sm"
    ocr_enabled: bool = True

    # Optional external integrations (NOT required for core operation)
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_country: str = "in"
    onet_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
