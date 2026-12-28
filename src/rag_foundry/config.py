"""Application configuration powered by pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["mock", "openai", "gemini"]
RerankerProviderName = Literal["heuristic", "llm", "none"]


class Settings(BaseSettings):
    """Runtime settings read from environment variables or an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "RAG Foundry"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8084, ge=1, le=65535)
    api_token: str = ""

    database_url: str = (
        "postgresql+psycopg://rag_foundry:rag_foundry_dev@127.0.0.1:5432/rag_foundry"
    )

    llm_provider: ProviderName = "mock"
    embedding_provider: ProviderName = "mock"
    embedding_dim: int = Field(default=384, ge=32, le=4096)

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "models/text-embedding-004"

    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    reranker_provider: RerankerProviderName = "heuristic"
    rerank_candidate_multiplier: int = Field(default=3, ge=1, le=5)
    conversation_history_turns: int = Field(default=5, ge=1, le=20)
    chunk_size: int = Field(default=750, ge=150, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_query_retries: int = Field(default=1, ge=0, le=3)

    @property
    def active_llm_model(self) -> str:
        if self.llm_provider == "openai":
            return self.openai_model
        if self.llm_provider == "gemini":
            return self.gemini_model
        return "grounded-mock-v1"

    @property
    def active_embedding_model(self) -> str:
        if self.embedding_provider == "openai":
            return self.openai_embedding_model
        if self.embedding_provider == "gemini":
            return self.gemini_embedding_model
        return f"deterministic-hash-{self.embedding_dim}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def clear_settings_cache() -> None:
    """Reset cached settings (useful in tests)."""
    get_settings.cache_clear()
