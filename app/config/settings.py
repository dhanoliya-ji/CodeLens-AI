"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application configuration validated via Pydantic."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="CodeLens AI")
    app_env: Literal["development", "testing", "production"] = Field(
        default="development"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    data_dir: Path = Field(default=Path("data"))

    # LLM Configuration (configurable without changing application code)
    llm_provider: Literal["gemini", "groq"] = Field(default="gemini")
    llm_model: str = Field(default="gemini-2.5-flash")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # API Keys (SecretStr prevents accidental exposure in logs/tracebacks)
    gemini_api_key: SecretStr | None = Field(default=None)
    groq_api_key: SecretStr | None = Field(default=None)

    # Embedding Configuration
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_device: Literal["auto", "cuda", "cpu"] = Field(default="auto")

    # Observability (LangSmith)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: SecretStr | None = Field(default=None)
    langsmith_project: str = Field(default="codelens-ai")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
