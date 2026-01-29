"""Configuration management using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore extra env vars like old google_api_key
    )

    # API Settings
    app_name: str = "RAG Answering Engine"
    app_version: str = "1.0.0"
    debug: bool = False

    # Ollama Settings
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "llama3.2"
    llm_model: str = "llama3.2"
    llm_temperature: float = 0.1

    # Document Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_file_size_mb: int = 50

    # Vector Store
    top_k_results: int = 5
    relevance_threshold: float = 0.5

    # Storage Paths
    storage_path: Path = Path("storage")

    @property
    def documents_path(self) -> Path:
        return self.storage_path / "documents"

    @property
    def index_path(self) -> Path:
        return self.storage_path / "index"

    def ensure_directories(self) -> None:
        """Create storage directories if they don't exist."""
        self.documents_path.mkdir(parents=True, exist_ok=True)
        self.index_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
