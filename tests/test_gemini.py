import json

import httpx
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.gemini import GeminiLLM
from app.llm import LLMError


class Out(BaseModel):
    answer: str


def ok(text: str) -> httpx.Response:
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps({"answer": text})}]}, "finishReason": "STOP"}]}
    return httpx.Response(200, json=body)


DAILY = httpx.Response(429, text='{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}')


def llm(handler) -> tuple[GeminiLLM, list[str]]:
    seen: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path.split("/models/")[1].split(":")[0])
        return handler(request, len(seen))

    settings = Settings(
        ai_llm="gemini",
        gemini_api_key="k",
        ai_service_key="x" * 32,
        gemini_model="main",
        gemini_fast_model="lite",
        gemini_fallback_models="spare",
    )
    return GeminiLLM(settings, httpx.AsyncClient(transport=httpx.MockTransport(record))), seen


async def ask(g: GeminiLLM):
    return await g.structured(system="s", messages=[{"role": "user", "content": "q"}], schema=Out, effort="low", mock=lambda: Out(answer="-"))


@pytest.mark.anyio
async def test_daily_quota_moves_to_next_model_without_waiting():
    g, seen = llm(lambda r, n: DAILY if n == 1 else ok("from lite"))
    assert (await ask(g)).answer == "from lite"
    assert seen == ["main", "lite"]


@pytest.mark.anyio
async def test_all_models_out_of_quota_reports_daily_quota():
    g, seen = llm(lambda r, n: DAILY)
    with pytest.raises(LLMError) as err:
        await ask(g)
    assert err.value.code == "DAILY_QUOTA_EXHAUSTED"
    assert seen == ["main", "lite", "spare"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_backup_key_is_used_when_the_primary_key_is_out_of_quota():
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["x-goog-api-key"])
        return DAILY if request.headers["x-goog-api-key"] == "primary" else ok("from backup")

    settings = Settings(
        ai_llm="gemini",
        gemini_api_key="primary",
        gemini_backup_api_key="backup",
        ai_service_key="x" * 32,
        gemini_model="main",
        gemini_fast_model="lite",
        gemini_fallback_models="spare",
    )
    g = GeminiLLM(settings, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert (await ask(g)).answer == "from backup"
    assert keys == ["primary", "backup"]
