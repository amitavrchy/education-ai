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
