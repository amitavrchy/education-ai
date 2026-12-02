import base64

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import CriterionScore, Dimensions, EvaluateRequest, EvaluationOutput
from app.services import embeddings, evaluation, tutor

KEY = {"X-Internal-Key": "test-key-0123456789abcdef0123456789abcdef"}
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
PASSAGES = [
    {
        "id": "psg-1",
        "book_title": "পদার্থবিজ্ঞান",
        "chapter_title": "গতি",
        "page": 12,
        "text": "বেগের পরিবর্তনের হারকে ত্বরণ বলে।",
    },
    {"id": "psg-2", "book_title": "পদার্থবিজ্ঞান", "chapter_title": "বল", "page": 30, "text": "F = ma"},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_is_open(client):
    assert client.get("/health").json()["llm"] == "mock"


def test_requires_internal_key(client):
    assert client.post("/v1/embed", json={"texts": ["x"]}).status_code == 401
    assert client.post("/v1/embed", json={"texts": ["x"]}, headers={"X-Internal-Key": "wrong"}).status_code == 401


def test_tutor_json_cites_only_given_passages(client):
    r = client.post("/v1/tutor/answer", json={"query": "ত্বরণ কী?", "passages": PASSAGES}, headers=KEY)
    body = r.json()
    assert r.status_code == 200 and body["simulated"] is True and body["grounded"] is True
    assert body["cited_passage_ids"] == ["psg-1"]


def test_tutor_stream_events(client):
    with client.stream(
        "POST",
        "/v1/tutor/answer",
        json={"query": "ত্বরণ", "passages": PASSAGES},
        headers={**KEY, "Accept": "text/event-stream"},
    ) as r:
        text = "".join(r.iter_text())
    assert "event: delta" in text and "event: done" in text


def test_citation_parsing_ignores_invented_numbers():
    req = tutor.TutorRequest(query="q", passages=PASSAGES)
    assert tutor.cited_ids(req, "a [2] b [9] c [1] [2]") == ["psg-2", "psg-1"]


def test_history_must_start_with_user():
    req = tutor.TutorRequest(
        query="q", history=[{"role": "assistant", "content": "hi"}, {"role": "user", "content": "x"}]
    )
    msgs = tutor.messages(req)
    assert msgs[0]["role"] == "user" and msgs[-1]["role"] == "user"


def test_evaluate_typed_answer(client):
    r = client.post(
        "/v1/evaluate",
        json={
            "question_text": "ত্বরণ কী?",
            "model_answer": "বেগের পরিবর্তনের হারকে ত্বরণ বলে",
            "max_marks": 2,
            "answer_text": "বেগের পরিবর্তনের হার ত্বরণ",
        },
        headers=KEY,
    )
    body = r.json()
    assert r.status_code == 200 and 0 <= body["total_marks"] <= 2 and body["simulated"] is True


def test_evaluate_requires_an_answer(client):
    r = client.post("/v1/evaluate", json={"question_text": "q", "max_marks": 2}, headers=KEY)
    assert r.status_code == 422 and r.json()["code"] == "NO_ANSWER"


def test_evaluation_clamps_model_arithmetic():
    req = EvaluateRequest(
        question_text="q",
        max_marks=5,
        rubric=[{"criterion": "a", "marks": 2}, {"criterion": "b", "marks": 3}],
        answer_text="x",
    )
    out = EvaluationOutput(
        transcribed_text="x",
        rubric=[
            CriterionScore(criterion="a", max=9, awarded=7, comment=""),
            CriterionScore(criterion="b", max=3, awarded=-1, comment=""),
        ],
        total_marks=99,
        dimensions=Dimensions(concept=150, calculation=-3, presentation=50),
        missing_points=[],
        suggestions=[],
        confidence=4,
    )
    fixed = evaluation._clamp(out, req)
    assert [s.awarded for s in fixed.rubric] == [2, 0] and fixed.total_marks == 2
    assert fixed.dimensions.concept == 100 and fixed.dimensions.calculation == 0 and fixed.confidence == 1


def test_ocr_validates_image_signature(client):
    ok = client.post("/v1/ocr", json={"images": [{"media_type": "image/png", "data": PNG}], "solve": True}, headers=KEY)
    assert ok.status_code == 200 and ok.json()["solution"] is not None
    bad = client.post("/v1/ocr", json={"images": [{"media_type": "image/jpeg", "data": PNG}]}, headers=KEY)
    assert bad.status_code == 422 and bad.json()["code"] == "INVALID_IMAGE"


@pytest.mark.parametrize("qtype", ["mcq", "short", "creative"])
def test_generate_question_shapes(client, qtype):
    r = client.post(
        "/v1/questions/generate", json={"subject": "Physics", "chapter": "গতি", "type": qtype, "count": 3}, headers=KEY
    )
    qs = r.json()["questions"]
    assert r.status_code == 200 and len(qs) == 3 and all(q["type"] == qtype for q in qs)
    if qtype == "creative":
        assert all(len(q["cq_parts"]) == 4 for q in qs)


def test_embeddings_are_normalised_and_similar_for_similar_text(client):
    r = client.post(
        "/v1/embed",
        json={"texts": ["বেগের পরিবর্তনের হার", "বেগের পরিবর্তনের হার ত্বরণ", "photosynthesis in leaves"]},
        headers=KEY,
    )
    a, b, c = r.json()["vectors"]
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=False))  # noqa: E731
    assert abs(dot(a, a) - 1) < 1e-3 and dot(a, b) > dot(a, c)
    assert embeddings.embed("x") == embeddings.embed("x")


def test_validation_errors_use_backend_shape(client):
    r = client.post("/v1/questions/generate", json={"subject": "x", "chapter": "y", "count": 99}, headers=KEY)
    assert r.status_code == 422 and r.json()["code"] == "VALIDATION" and "count" in r.json()["errors"]


def test_tutor_respond_maps_citations_and_follow_ups(client):
    r = client.post("/v1/tutor/respond", headers=KEY, json={"query": "ত্বরণ কী?", "passages": PASSAGES})
    assert r.status_code == 200
    body = r.json()
    assert body["cited_passage_ids"] == ["psg-1"]
    assert len(body["follow_ups"]) == 3
    assert body["simulated"] is True


def test_avatar_answer_only_cites_given_pages(client):
    pages = [{"page": 8, "chapter_title": "গতি", "heading": "ত্বরণ", "text": "বেগের পরিবর্তনের হার ত্বরণ।"}]
    r = client.post(
        "/v1/avatar/answer",
        headers=KEY,
        json={"query": "ত্বরণ কী?", "book_title": "পদার্থবিজ্ঞান", "avatar_name": "সাবরিনা আপা", "pages": pages},
    )
    assert r.status_code == 200
    assert r.json()["cited_pages"] == [8]
    assert r.json()["grounded"] == "book"
    empty = client.post(
        "/v1/avatar/answer",
        headers=KEY,
        json={"query": "photosynthesis", "book_title": "পদার্থবিজ্ঞান", "avatar_name": "আপা", "pages": []},
    )
    assert empty.json()["grounded"] == "out_of_scope"


def test_voice_oral_exam_scores_and_tutor_does_not(client):
    first = client.post("/v1/voice/reply", headers=KEY, json={"text": "শুরু", "mode": "oral_exam"}).json()
    assert first["score"] is None and first["next_question"]
    oral = client.post(
        "/v1/voice/reply",
        headers=KEY,
        json={"text": "বেগের পরিবর্তন", "mode": "oral_exam", "oral_question": "ত্বরণ কাকে বলে?"},
    ).json()
    assert oral["score"]["max"] <= 3 and oral["next_question"]
    tutor_turn = client.post("/v1/voice/reply", headers=KEY, json={"text": "ত্বরণ কী?"}).json()
    assert tutor_turn["score"] is None and tutor_turn["next_question"] == ""


def test_audio_flashcards_notes_and_writing(client):
    lesson = client.post(
        "/v1/audio/lesson", headers=KEY, json={"subject": "পদার্থ", "chapter": "গতি", "topics": ["ত্বরণ"]}
    ).json()
    assert lesson["segments"] and lesson["title"]
    cards = client.post(
        "/v1/study/flashcards", headers=KEY, json={"subject": "পদার্থ", "chapter": "গতি", "topics": ["ত্বরণ", "বেগ"]}
    ).json()
    assert len(cards["cards"]) == 2
    note = client.post(
        "/v1/study/notes", headers=KEY, json={"kind": "short", "chapter": "গতি", "topics": ["ত্বরণ"]}
    ).json()
    assert note["html"].startswith("<h2>")
    writing = client.post(
        "/v1/english/writing", headers=KEY, json={"text": "I goes to school.", "min_words": 50, "max_words": 120}
    ).json()
    assert 0 <= writing["overall"] <= 100


def test_note_html_keeps_only_simple_tags():
    from app.services.study import ALLOWED_TAGS

    assert ALLOWED_TAGS.sub("", "<h2>x</h2><script>alert(1)</script><img src=x onerror=1><p>y</p>") == (
        "<h2>x</h2>alert(1)<p>y</p>"
    )


def test_gemini_converts_messages():
    from app.gemini import _clean_schema, to_contents

    contents = to_contents(
        [
            {"role": "user", "content": [{"type": "image", "source": {"media_type": "image/png", "data": "AAA"}}]},
            {"role": "assistant", "content": "ok"},
        ]
    )
    assert contents[0]["parts"][0] == {"inline_data": {"mime_type": "image/png", "data": "AAA"}}
    assert contents[1] == {"role": "model", "parts": [{"text": "ok"}]}
    assert _clean_schema(
        {"title": "X", "type": "object", "properties": {"title": {"title": "T", "type": "string"}}}
    ) == {"type": "object", "properties": {"title": {"type": "string"}}}


def test_solve_text(client):
    r = client.post("/v1/solve", headers=KEY, json={"text": "2x + 3 = 7"})
    assert r.status_code == 200
    assert r.json()["steps"]


def test_gemini_retries_rate_limits_then_uses_the_fast_model():
    import asyncio

    import httpx

    from app.config import Settings
    from app.gemini import GeminiLLM

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) < 3:
            return httpx.Response(429, json={"error": {"details": [{"retryDelay": "0s"}]}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"answer": "ok"}'}]}}]})

    settings = Settings(ai_service_key="x" * 32, ai_llm="gemini", gemini_api_key="k")
    llm = GeminiLLM(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    data = asyncio.run(llm._post(f"https://example.test/models/{settings.gemini_model}:generateContent", {}))
    assert data["candidates"][0]["content"]["parts"][0]["text"] == '{"answer": "ok"}'
    assert calls[-1].endswith(f"{settings.gemini_fast_model}:generateContent")
    assert len(calls) == 3


def test_tts_mock_returns_wav(client):
    r = client.post("/v1/tts", headers=KEY, json={"text": "আসসালামু আলাইকুম", "language": "bn"})
    assert r.status_code == 200
    assert base64.b64decode(r.json()["data"]).startswith(b"RIFF")
    assert r.json()["simulated"] is True


def test_tts_wraps_raw_pcm_and_falls_back_on_rate_limits():
    import asyncio

    import httpx

    from app.config import Settings
    from app.schemas import SpeechRequest
    from app.services import speech

    pcm = base64.b64encode(b"\0\0" * 2400).decode()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(429, json={})
        inline = {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": pcm}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"inlineData": inline}]}}]})

    settings = Settings(ai_service_key="x" * 32, ai_llm="gemini", gemini_api_key="k")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = asyncio.run(speech.synthesize(settings, client, SpeechRequest(text="**ত্বরণ** $a$")))
    assert base64.b64decode(out.data).startswith(b"RIFF")
    assert len(calls) == 2 and out.model == settings.gemini_tts_models.split(",")[1]
