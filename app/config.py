from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment configuration, validated at startup."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_llm: Literal["mock", "anthropic"] = "mock"
    ai_model: str = "claude-opus-5-5"
    ai_refusal_fallback: bool = True
    ai_service_key: str = Field(min_length=32)
    ai_port: int = 8100
    ai_max_image_mb: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
