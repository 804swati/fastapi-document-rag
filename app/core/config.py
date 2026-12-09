"""Application settings, loaded from environment variables / a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration lives here so no other module reads os.environ."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    qdrant_url: str = ""
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "documents"

    redis_url: str = "redis://localhost:6379/0"
    chat_history_turns: int = 10
    chat_ttl_seconds: int = 86_400

    database_url: str = "sqlite:///./data/app.db"
    upload_max_mb: int = 10
    retrieval_top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    """Return one cached Settings instance for the whole process."""
    return Settings()
