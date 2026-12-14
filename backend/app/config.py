"""Centralized application configuration loaded from environment / .env."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nvidia_api_key: str = Field(min_length=1)
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    app_env: str = "development"
    log_level: str = "INFO"

    min_postings: int = Field(default=30, ge=1)
    target_postings: int = Field(default=100, ge=1)
    max_search_retries: int = Field(default=2, ge=0)
    max_analysis_batch_size: int = Field(default=200, ge=1, le=500)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def __getattr__(name: str) -> Settings:
    # Lazy module-level `settings` so importing app.config without .env doesn't crash unit tests.
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
