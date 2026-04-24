# ============================================================
# backend/config.py
# ============================================================
# Central config — reads from .env file.
# WHY pydantic-settings?
# It validates every env variable at startup. If you forget
# to set ANTHROPIC_API_KEY, the app crashes immediately with
# a clear error instead of failing mysteriously mid-request.
# ============================================================

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Anthropic
    anthropic_api_key: str

    # Postgres
    postgres_user: str = "mnemo"
    postgres_password: str = "mnemo123"
    postgres_db: str = "mnemo"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # ChromaDB
    chroma_host: str = "localhost"
    chroma_port: int = 8001

    # Paths
    upload_path: str = "/data/uploads"
    chroma_path: str = "/data/chromadb"

    # Collections
    memory_collection: str = "mnemo_memory"
    docs_collection: str = "mnemo_docs"
    conversations_collection: str = "mnemo_conversations"

    # Memory
    memory_extraction_threshold: int = 3
    max_memories_per_query: int = 5
    max_docs_per_query: int = 5

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Cached settings instance.
    lru_cache means this only reads the .env file once
    no matter how many times get_settings() is called.
    """
    return Settings()
