"""Typed configuration, read from environment variables (and from a local .env file if there is one)."""
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting has a default, so the app starts without any configuration.

    Environment variable names are the field names in capitals: MODELS_DIR, MAX_LEN, LOG_LEVEL, LOG_FORMAT, GIT_COMMIT.
    A wrong value (for example MAX_LEN=abc) stops the start-up with a clear error.
    """
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    models_dir: str = Field("models", description="folder with the fine-tuned models (fabert, tooka_large)")
    max_len: int = Field(128, ge=8, le=512, description="maximum number of tokens the models read")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"
    upload_max_bytes: int = Field(1_000_000, ge=1_000, le=20_000_000, description="largest accepted upload, in bytes")
    upload_max_rows: int = Field(500, ge=1, le=10_000, description="most rows accepted in one uploaded file")
    warm_up: bool = Field(True, description="run one prediction per mode at start-up so the first request is fast")
    git_commit: str = Field("unknown", description="commit this build comes from (set by the build, shown in /v1/model-info)")


@lru_cache
def get_settings() -> Settings:
    """One Settings object per process (read once, then cached)."""
    return Settings()
