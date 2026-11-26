"""Request and response models. Output models (sent to Claude as JSON schemas) forbid extra keys
and avoid numeric range constraints; values are clamped after parsing instead."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["bn", "en", "mixed"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── Shared inputs ─────────────────────────────────────────────────────────


class ImageInput(BaseModel):
    media_type: Literal["image/jpeg", "image/png", "image/webp", "image/gif"]
    data: str = Field(description="Base64 image bytes (no data: prefix)", max_length=20_000_000)


class Passage(BaseModel):
    id: str = Field(max_length=200)
    book_title: str = Field(default="", max_length=300)
    chapter_title: str = Field(default="", max_length=300)
    page: int = 0
    text: str = Field(max_length=8000)


# ── Tutor ─────────────────────────────────────────────────────────────────


class TutorContext(BaseModel):
    level_code: str = "SSC"
    grade: int = 10
    subject: str | None = Field(default=None, max_length=200)
    chapter: str | None = Field(default=None, max_length=300)
    mode: str = Field(default="simple", max_length=40)
    language: Language = "bn"


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=12_000)


class TutorRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    context: TutorContext = TutorContext()
    passages: list[Passage] = Field(default_factory=list, max_length=12)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


class TutorAnswer(BaseModel):
    content: str
    cited_passage_ids: list[str]
    grounded: bool
    simulated: bool
    model: str


# ── Answer evaluation ─────────────────────────────────────────────────────


class RubricCriterion(BaseModel):
    criterion: str = Field(max_length=300)
    marks: float = Field(ge=0, le=100)
    description: str = Field(default="", max_length=1000)


class EvaluateRequest(BaseModel):
    question_text: str = Field(min_length=1, max_length=8000)
    model_answer: str = Field(default="", max_length=12_000)
    max_marks: float = Field(gt=0, le=100)
    rubric: list[RubricCriterion] = Field(default_factory=list, max_length=20)
    answer_text: str | None = Field(default=None, max_length=20_000)
    images: list[ImageInput] = Field(default_factory=list, max_length=6)
    language: Language = "bn"


class CriterionScore(Strict):
    criterion: str
    max: float
    awarded: float
    comment: str


class Dimensions(Strict):
    concept: int
    calculation: int
    presentation: int


class EvaluationOutput(Strict):
    transcribed_text: str
    rubric: list[CriterionScore]
    total_marks: float
    dimensions: Dimensions
    missing_points: list[str]
    suggestions: list[str]
    confidence: float


class EvaluationResult(EvaluationOutput):
    simulated: bool
    model: str


# ── OCR / photo solver ────────────────────────────────────────────────────


class OcrRequest(BaseModel):
    images: list[ImageInput] = Field(min_length=1, max_length=4)
    solve: bool = False
    subject_hint: str | None = Field(default=None, max_length=200)
    language: Language = "bn"


class Solution(Strict):
    steps: list[str]
    answer: str
    explanation: str


class OcrOutput(Strict):
    readable: bool
    text: str
    confidence: float
    detected_subject: str
    solution: Solution | None


class OcrResult(OcrOutput):
    simulated: bool
    model: str


# ── Question generation ───────────────────────────────────────────────────


class GenerateRequest(BaseModel):
    subject: str = Field(max_length=200)
    chapter: str = Field(max_length=300)
    topic: str | None = Field(default=None, max_length=300)
    level_code: str = "SSC"
    type: Literal["mcq", "short", "creative"] = "mcq"
    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"
    count: int = Field(default=5, ge=1, le=10)
    language: Language = "bn"
    passages: list[Passage] = Field(default_factory=list, max_length=8)


class Option(Strict):
    id: str
    text: str


class CqPart(Strict):
    label: str
    level: Literal["knowledge", "comprehension", "application", "higher_order"]
    question: str
    answer: str
    marks: int


class GeneratedQuestion(Strict):
    type: Literal["mcq", "short", "creative"]
    stem: str
    options: list[Option]
    correct_option_id: str
    cq_parts: list[CqPart]
    answer: str
    explanation: str
    difficulty: Literal["easy", "medium", "hard"]
    marks: int
    source_passage_ids: list[str]


class GeneratedSet(Strict):
    questions: list[GeneratedQuestion]


class GenerateResult(GeneratedSet):
    simulated: bool
    model: str


# ── Embeddings ────────────────────────────────────────────────────────────


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


class EmbedResult(BaseModel):
    model: str
    dimensions: int
    vectors: list[list[float]]
