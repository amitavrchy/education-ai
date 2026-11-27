"""
Model access. Every AI feature goes through `LLM`, so the provider can be swapped without touching
feature code. `AnthropicLLM` calls Claude through the official SDK; `MockLLM` is an offline,
deterministic stand-in for development and tests (its results are flagged `simulated`).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from app.config import Settings

T = TypeVar("T", bound=BaseModel)
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Server-side refusal fallback: on a policy decline the API re-runs the request on a fallback
# model inside the same call, routed by refusal category ("default").
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    """A model call failed. `code` is returned to the backend; `status` is the HTTP status."""

    def __init__(self, code: str, status: int, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code
        self.status = status


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0


class LLM(Protocol):
    name: str
    simulated: bool

    def stream_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        effort: Effort,
        mock_text: str,
        usage: Usage,
        fast: bool = False,
    ) -> AsyncIterator[str]: ...

    async def structured(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[T],
        effort: Effort,
        mock: Callable[[], T],
        usage: Usage | None = None,
        fast: bool = False,
    ) -> T: ...


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema for structured outputs (models use extra="forbid" → additionalProperties: false)."""
    return model.model_json_schema()


class AnthropicLLM:
    name = "anthropic"
    simulated = False

    def __init__(self, settings: Settings) -> None:
        # Credentials: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
        self._client = anthropic.AsyncAnthropic()
        self._model = settings.ai_model
        self._fallback = settings.ai_refusal_fallback

    def _system(self, system: str) -> list[dict[str, Any]]:
        # The system prompt is stable per feature, so it is a cacheable prefix; per-request content
        # (passages, answers, images) goes in the user message after it.
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def _extra(self) -> dict[str, Any]:
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"} if self._fallback else {}

    @staticmethod
    def _map_error(error: Exception) -> LLMError:
        if isinstance(error, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
            return LLMError("AI_NOT_CONFIGURED", 503)
        if isinstance(error, anthropic.RateLimitError):
            return LLMError("UPSTREAM_RATE_LIMITED", 429)
        if isinstance(error, anthropic.BadRequestError | anthropic.NotFoundError):
            return LLMError("UPSTREAM_BAD_REQUEST", 502, str(error))
        if isinstance(error, anthropic.APIStatusError):
            return LLMError("UPSTREAM_ERROR", 502 if error.status_code < 500 else 503)
        if isinstance(error, anthropic.APIConnectionError):
            return LLMError("UPSTREAM_UNAVAILABLE", 503)
        return LLMError("UPSTREAM_ERROR", 502, str(error))

    @staticmethod
    def _check_stop(message: Any) -> None:
        if message.stop_reason == "refusal":
            raise LLMError("SAFETY_BLOCKED", 422)
        if message.stop_reason == "max_tokens":
            raise LLMError("OUTPUT_TRUNCATED", 502)

    @staticmethod
    def _record(usage: Usage | None, message: Any) -> None:
        if usage is None:
            return
        u = message.usage
        usage.input_tokens += u.input_tokens or 0
        usage.output_tokens += u.output_tokens or 0
        usage.cache_read_input_tokens += getattr(u, "cache_read_input_tokens", 0) or 0

    async def stream_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        effort: Effort,
        mock_text: str,
        usage: Usage,
        fast: bool = False,
    ) -> AsyncIterator[str]:
        try:
            async with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=64000,
                system=self._system(system),
                messages=messages,
                output_config={"effort": effort},
                **self._extra(),
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except anthropic.APIError as error:
            raise self._map_error(error) from error
        self._record(usage, final)
        if final.stop_reason == "refusal":
            raise LLMError("SAFETY_BLOCKED", 422)

    async def structured(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[T],
        effort: Effort,
        mock: Callable[[], T],
        usage: Usage | None = None,
        fast: bool = False,
    ) -> T:
        try:
            async with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=32000,
                system=self._system(system),
                messages=messages,
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": json_schema_for(schema)}},
                **self._extra(),
            ) as stream:
                message = await stream.get_final_message()
        except anthropic.APIError as error:
            raise self._map_error(error) from error
        self._record(usage, message)
        self._check_stop(message)
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            return schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as error:
            raise LLMError("UPSTREAM_BAD_OUTPUT", 502, str(error)) from error


class MockLLM:
    """Offline stand-in: returns the caller-provided deterministic result. Never calls a network."""

    name = "mock"
    simulated = True

    async def stream_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        effort: Effort,
        mock_text: str,
        usage: Usage,
        fast: bool = False,
    ) -> AsyncIterator[str]:
        for i in range(0, len(mock_text), 24):
            yield mock_text[i : i + 24]

    async def structured(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[T],
        effort: Effort,
        mock: Callable[[], T],
        usage: Usage | None = None,
        fast: bool = False,
    ) -> T:
        return mock()


def build_llm(settings: Settings) -> LLM:
    if settings.ai_llm == "gemini":
        from app.gemini import GeminiLLM

        return GeminiLLM(settings)
    return AnthropicLLM(settings) if settings.ai_llm == "anthropic" else MockLLM()
