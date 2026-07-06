"""Application configuration via environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    google_api_key: str | None = None
    openai_api_key: str | None = None
    llm_provider: Literal["gemini", "openai"] = "gemini"
    llm_model: str = "gemini-2.0-flash"
    report_model: str = "gemini-2.0-flash"

    # Search
    tavily_api_key: str | None = None
    serper_api_key: str | None = None
    search_provider: Literal["tavily", "serper", "mock"] = "tavily"

    # Re-ranking
    cohere_api_key: str | None = None
    reranker_provider: Literal["cohere", "bge"] = "bge"

    # Vector DB
    chroma_persist_dir: Path = Field(default=Path("./data/chroma_db"))
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    documents_dir: Path = Field(default=Path("./data/documents"))

    # Evaluation
    phoenix_collector_endpoint: str = "http://localhost:6006"

    # Graph
    max_research_iterations: int = 3
    critic_confidence_threshold: float = 0.75

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]


@lru_cache
def get_settings() -> Settings:
    return Settings()
