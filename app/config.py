from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment configuration, validated at startup."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_llm: Literal["mock", "anthropic", "gemini"] = "mock"
    ai_model: str = "claude-opus-5-5"
    # Gemini (Google AI Studio key). ai_fast_model serves short, latency-sensitive replies (voice, avatar).
    gemini_api_key: str = ""
    # Optional second key (ideally another Google project, so it has its own free-tier quota).
    # Used when the primary key is rate limited, out of quota (429) or rejected (401/403).
    gemini_backup_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    # Tried in order when a model is rate limited or out of its daily (free-tier) quota.
    gemini_fallback_models: str = "gemini-3.1-flash-lite,gemini-flash-lite-latest,gemini-3.6-flash,gemini-3.8-flash"
    # Text-to-speech (Bangla voices are missing on most browsers/phones, so speech is made here).
    gemini_tts_models: str = "gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts,gemini-2.5-flash-preview-tts"
    gemini_timeout_s: float = 90
    ai_refusal_fallback: bool = True
    ai_service_key: str = Field(min_length=32)
    ai_port: int = 8100
    ai_max_image_mb: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
