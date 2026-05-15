"""Runtime configuration. Env-driven."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SEMCACHE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "text-embedding-3-small"

    # Cache backend selection.
    backend: str = "memory"  # "memory" | "redis"
    redis_url: str = "redis://localhost:6379/0"
    in_memory_capacity: int = Field(default=10_000, ge=10)
    cache_file: Path | None = None

    # Per-temperature similarity thresholds.
    threshold_low_temp: float = Field(default=0.92, ge=0.0, le=1.0)
    threshold_high_temp: float = Field(default=0.98, ge=0.0, le=1.0)
    high_temp_cutoff: float = Field(default=0.4, ge=0.0, le=2.0)
    bypass_above_temp: float = Field(default=1.0, ge=0.0, le=2.0)

    # TTL tiers (seconds).
    ttl_default_s: int = Field(default=3600, ge=0)
    ttl_long_s: int = Field(default=86400, ge=0)
    ttl_short_s: int = Field(default=300, ge=0)

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8200, ge=1, le=65535)
    request_timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=1, ge=0)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_thresholds(self) -> Settings:
        if self.threshold_low_temp > self.threshold_high_temp:
            raise ValueError("threshold_low_temp must be <= threshold_high_temp")
        if self.ttl_short_s > self.ttl_default_s or self.ttl_default_s > self.ttl_long_s:
            raise ValueError("ttl_short_s <= ttl_default_s <= ttl_long_s required")
        return self


def load_settings(**overrides: Any) -> Settings:
    return Settings(**overrides)
