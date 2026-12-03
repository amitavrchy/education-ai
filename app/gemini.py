"""Gemini (Google AI Studio) provider over the REST API.

Messages arrive in the shared Anthropic-style shape (role + text/image blocks) and are converted to
Gemini `contents`. Structured outputs use `responseJsonSchema` with the Pydantic schema and are
re-validated here, exactly like the Anthropic provider.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app import usage_log
from app.config import Settings
from app.llm import Effort, LLMError, Usage, json_schema_for

T = TypeVar("T", bound=BaseModel)

BASE = "https://generativelanguage.googleapis.com/v1beta"
log = logging.getLogger("gemini.usage")
MAX_RETRY_WAIT_S = 20.0
# Statuses that a different API key (another project's quota, or a valid key) may not hit.
KEY_FALLBACK_STATUSES = (401, 403, 429)


def key_failed(res: httpx.Response) -> bool:
    """True when another key could succeed: 401/403/429, or 400 API_KEY_INVALID (bad or expired key)."""
    return res.status_code in KEY_FALLBACK_STATUSES or (res.status_code == 400 and "API_KEY_INVALID" in res.text)


def key_rejected(res: httpx.Response) -> bool:
    return res.status_code in (401, 403) or (res.status_code == 400 and "API_KEY_INVALID" in res.text)


def api_keys(settings: Settings) -> list[str]:
    """Primary key first, then the backup key (if set and different)."""
    keys = [k.strip() for k in (settings.gemini_api_key, settings.gemini_backup_api_key) if k and k.strip()]
    return list(dict.fromkeys(keys))


def _thinking(effort: Effort) -> dict[str, Any]:
    level = {"low": "low", "medium": "medium"}.get(effort, "high")
    return {"thinkingConfig": {"thinkingLevel": level}}


def to_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-style messages → Gemini contents (assistant → model, image blocks → inline data)."""
    contents = []
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        parts = []
        for b in blocks:
            if b.get("type") in ("image", "document", "audio"):
                src = b["source"]
                parts.append({"inline_data": {"mime_type": src["media_type"], "data": src["data"]}})
            elif b.get("text"):
                parts.append({"text": b["text"]})
        if parts:
            contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
    return contents


def _clean_schema(schema: Any) -> Any:
    """Drops Pydantic's `title`/`default` annotations recursively (property *names* are kept)."""
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in {"title", "default"}:
            continue
        if k in {"properties", "$defs"} and isinstance(v, dict):
            out[k] = {name: _clean_schema(sub) for name, sub in v.items()}
        else:
            out[k] = _clean_schema(v)
    return out


class GeminiLLM:
    name = "gemini"
    simulated = False

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required when AI_LLM=gemini")
        self._keys = api_keys(settings)
        self._model = settings.gemini_model
        self._fast = settings.gemini_fast_model
        self._embedding_model = settings.gemini_embedding_model
        self._fallbacks = [x.strip() for x in settings.gemini_fallback_models.split(",") if x.strip()]
        self._client = client or httpx.AsyncClient(timeout=settings.gemini_timeout_s)

    @property
    def model(self) -> str:
        return self._model

    def _headers(self, key: str | None = None) -> dict[str, str]:
        return {"x-goog-api-key": key or self._keys[0], "content-type": "application/json"}

    def _demote(self, key: str) -> None:
        """A rejected key (401/403) goes to the back so later calls start with the working one."""
        if len(self._keys) > 1 and self._keys[0] == key:
            self._keys.append(self._keys.pop(0))

    async def _send(self, url: str, body: dict[str, Any]) -> httpx.Response:
        """One POST, moving on to the backup key when a key is rate limited, out of quota or rejected."""
        res: httpx.Response | None = None
        for i, key in enumerate(list(self._keys)):
            res = await self._client.post(url, headers=self._headers(key), json=body)
            if not key_failed(res) or i == len(self._keys) - 1:
                return res
            log.warning("gemini key #%d answered %s; trying the backup key", i + 1, res.status_code)
            if key_rejected(res):
                self._demote(key)
        assert res is not None
        return res

    def _body(self, system: str, messages: list[dict[str, Any]], effort: Effort, extra: dict[str, Any] | None = None):
        config = {**_thinking(effort), **(extra or {})}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": to_contents(messages),
            "generationConfig": config,
        }

    @staticmethod
    def _map_status(status: int, text: str) -> LLMError:
        if status in (401, 403):
            return LLMError("AI_NOT_CONFIGURED", 503)
        if status == 429:
            # A per-day free-tier quota won't recover by retrying in a minute.
            if "PerDay" in text:
                return LLMError("DAILY_QUOTA_EXHAUSTED", 429)
            return LLMError("UPSTREAM_RATE_LIMITED", 429)
        if status in (400, 404):
            return LLMError("UPSTREAM_BAD_REQUEST", 502, text[:500])
        return LLMError("UPSTREAM_ERROR", 503 if status >= 500 else 502, text[:500])

    @staticmethod
    def _log_usage(model: str, data: dict[str, Any]) -> None:
        """One line per call with the billed token counts (cost tracking); also kept in the daily
        usage file that /v1/usage reports from."""
        u = data.get("usageMetadata") or {}
        usage_log.record(
            data.get("modelVersion") or model,
            u.get("promptTokenCount", 0) or 0,
            (u.get("candidatesTokenCount", 0) or 0) + (u.get("thoughtsTokenCount", 0) or 0),
        )
        log.info(
            "usage model=%s in=%s out=%s think=%s cached=%s",
            data.get("modelVersion") or model,
            u.get("promptTokenCount", 0),
            u.get("candidatesTokenCount", 0),
            u.get("thoughtsTokenCount", 0),
            u.get("cachedContentTokenCount", 0),
        )

    @staticmethod
    def _record(usage: Usage | None, data: dict[str, Any]) -> None:
        if usage is None:
            return
        u = data.get("usageMetadata") or {}
        usage.input_tokens += u.get("promptTokenCount", 0) or 0
        usage.output_tokens += (u.get("candidatesTokenCount", 0) or 0) + (u.get("thoughtsTokenCount", 0) or 0)
        usage.cache_read_input_tokens += u.get("cachedContentTokenCount", 0) or 0

    @staticmethod
    def _text(data: dict[str, Any]) -> str:
        if (data.get("promptFeedback") or {}).get("blockReason"):
            raise LLMError("SAFETY_BLOCKED", 422)
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        c = candidates[0]
        if c.get("finishReason") in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}:
            raise LLMError("SAFETY_BLOCKED", 422)
        parts = (c.get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    @staticmethod
    def _retry_after(res: httpx.Response) -> float:
        """Seconds Gemini asks us to wait (RetryInfo.retryDelay or Retry-After), capped."""
        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', res.text)
        delay = float(m.group(1)) if m else float(res.headers.get("retry-after", 0) or 0)
        return max(1.0, min(delay or 2.0, MAX_RETRY_WAIT_S))

    def _chain(self, model: str) -> list[str]:
        """The model to try first, then the fallbacks (each has its own free-tier quota)."""
        out = [model]
        for m in [self._fast, *self._fallbacks]:
            if m and m not in out:
                out.append(m)
        return out

    async def _post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST with fallbacks: a per-minute rate limit is retried once on the same model; a used-up
        daily quota (or a second rate limit) moves on to the next model in the chain."""
        m = re.search(r"/models/([^:]+):", url)
        models = self._chain(m.group(1)) if m and "embed" not in m.group(1) else [m.group(1) if m else ""]
        res: httpx.Response | None = None
        for k, model in enumerate(models):
            target = url.replace(f"/models/{models[0]}:", f"/models/{model}:") if model else url
            for attempt in range(2):
                try:
                    res = await self._send(target, body)
                except httpx.HTTPError as error:
                    raise LLMError("UPSTREAM_UNAVAILABLE", 503, repr(error)) from error
                if res.status_code not in (429, 503) or "PerDay" in res.text or attempt == 1:
                    break
                await asyncio.sleep(self._retry_after(res))
            if res.status_code not in (429, 503) or k == len(models) - 1:
                break
        assert res is not None
        if res.status_code >= 400:
            raise self._map_status(res.status_code, res.text)
        data = res.json()
        if "usageMetadata" in data:
            self._log_usage(target.split("/models/")[1].split(":")[0], data)
        return data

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
        last: dict[str, Any] = {}
        models = self._chain(self._fast if fast else self._model)
        try:
            done = False
            for k, model in enumerate(models):
                url = f"{BASE}/models/{model}:streamGenerateContent?alt=sse"
                keys = list(self._keys)
                for i, key in enumerate(keys):
                    async with self._client.stream(
                        "POST", url, headers=self._headers(key), json=self._body(system, messages, effort)
                    ) as res:
                        if res.status_code >= 400:
                            text = (await res.aread()).decode(errors="ignore")
                            failed = res.status_code in KEY_FALLBACK_STATUSES or (
                                res.status_code == 400 and "API_KEY_INVALID" in text
                            )
                            if failed and i < len(keys) - 1:
                                log.warning("gemini key #%d answered %s; trying the backup key", i + 1, res.status_code)
                                if res.status_code != 429:
                                    self._demote(key)
                                continue  # same model, backup key
                            if res.status_code in (429, 503) and k < len(models) - 1:
                                break  # quota or overload on this model: try the next one
                            raise self._map_status(res.status_code, text)
                        async for line in res.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = json.loads(line[5:])
                            last = data
                            text = self._text(data)
                            if text:
                                yield text
                        done = True
                        break
                if done:
                    break
        except httpx.HTTPError as error:
            raise LLMError("UPSTREAM_UNAVAILABLE", 503, repr(error)) from error
        self._record(usage, last)
        if last:
            self._log_usage(self._model, last)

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
        model = self._fast if fast else self._model
        extra = {"responseMimeType": "application/json", "responseJsonSchema": _clean_schema(json_schema_for(schema))}
        data = await self._post(f"{BASE}/models/{model}:generateContent", self._body(system, messages, effort, extra))
        self._record(usage, data)
        if (data.get("candidates") or [{}])[0].get("finishReason") == "MAX_TOKENS":
            raise LLMError("OUTPUT_TRUNCATED", 502)
        text = self._text(data)
        try:
            return schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as error:
            raise LLMError("UPSTREAM_BAD_OUTPUT", 502, str(error)) from error

    async def embed(self, texts: list[str], dimensions: int) -> list[list[float]]:
        body = {
            "requests": [
                {
                    "model": f"models/{self._embedding_model}",
                    "content": {"parts": [{"text": t}]},
                    "outputDimensionality": dimensions,
                }
                for t in texts
            ]
        }
        data = await self._post(f"{BASE}/models/{self._embedding_model}:batchEmbedContents", body)
        return [e["values"] for e in data.get("embeddings", [])]
