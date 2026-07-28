import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Application Settings loaded dynamically from environment variables or .env file.
    """
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # API Configuration
    OPENAI_API_KEY: str = "mock-key-for-local-eval"
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Vector Store Configuration
    VECTOR_STORE_PATH: str = "./data/lancedb_store"
    VECTOR_TABLE_NAME: str = "rag_chunks"

    # Embedding Configuration
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # Chunking Defaults
    DEFAULT_CHUNK_SIZE: int = 500
    DEFAULT_CHUNK_OVERLAP: int = 50

    # RAG Pipeline Defaults
    DEFAULT_TOP_K: int = 3
    SIMILARITY_THRESHOLD: float = 0.25

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    @property
    def is_openai_configured(self) -> bool:
        """Check if valid OpenAI API key is set."""
        return bool(self.OPENAI_API_KEY and not self.OPENAI_API_KEY.startswith("mock-") and not self.OPENAI_API_KEY.startswith("your_"))

# Singleton instance
settings = Settings()
