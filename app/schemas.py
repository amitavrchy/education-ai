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


class SolveRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    subject_hint: str | None = Field(default=None, max_length=200)
    language: Language = "bn"


class SolveResult(Solution):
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


# ── Tutor (structured reply with follow-ups and warnings) ──────────────────


TutorWarning = Literal["low_confidence", "missing_kb", "conflicting_sources", "old_curriculum", "integrity", "safety"]


class TutorReplyOutput(Strict):
    content: str
    cited_sources: list[int]
    follow_ups: list[str]
    warnings: list[TutorWarning]
    confidence: float


class TutorReply(BaseModel):
    content: str
    cited_passage_ids: list[str]
    follow_ups: list[str]
    warnings: list[str]
    confidence: float
    grounded: bool
    simulated: bool
    model: str


# ── Book avatar ───────────────────────────────────────────────────────────


class BookPageInput(BaseModel):
    page: int
    chapter_title: str = Field(default="", max_length=300)
    heading: str = Field(default="", max_length=300)
    text: str = Field(max_length=6000)


class AvatarPersona(BaseModel):
    style: Literal["friendly", "formal", "socratic"] = "friendly"
    answer_length: Literal["short", "balanced", "detailed"] = "balanced"
    use_examples: bool = True


class AvatarRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    book_title: str = Field(max_length=300)
    avatar_name: str = Field(max_length=120)
    language: Language = "bn"
    persona: AvatarPersona = AvatarPersona()
    strict_scope: bool = True
    chapters: list[str] = Field(default_factory=list, max_length=60)
    pages: list[BookPageInput] = Field(default_factory=list, max_length=8)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)


class AvatarOutput(Strict):
    text: str
    spoken: str
    cited_pages: list[int]
    grounded: Literal["book", "greeting", "out_of_scope"]
    follow_ups: list[str]


class AvatarResult(AvatarOutput):
    simulated: bool
    model: str


# ── Voice tutor ───────────────────────────────────────────────────────────


class VoiceTurnInput(BaseModel):
    speaker: Literal["student", "tutor"]
    text: str = Field(max_length=4000)


class VoiceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    mode: Literal["tutor", "oral_exam"] = "tutor"
    language: Language = "bn"
    subject: str | None = Field(default=None, max_length=200)
    oral_question: str | None = Field(default=None, max_length=1000)
    turns: list[VoiceTurnInput] = Field(default_factory=list, max_length=20)


class OralScore(Strict):
    got: int
    max: int


class VoiceOutput(Strict):
    text: str
    next_question: str
    score: OralScore | None


class VoiceResult(VoiceOutput):
    simulated: bool
    model: str


# ── Audio lesson ──────────────────────────────────────────────────────────


class AudioLessonRequest(BaseModel):
    subject: str = Field(max_length=200)
    chapter: str = Field(max_length=300)
    topics: list[str] = Field(default_factory=list, max_length=30)
    passages: list[Passage] = Field(default_factory=list, max_length=8)
    language: Language = "bn"
    minutes: int = Field(default=5, ge=2, le=15)


class AudioSegment(Strict):
    title: str
    text: str


class AudioLessonOutput(Strict):
    title: str
    segments: list[AudioSegment]


class AudioLessonResult(AudioLessonOutput):
    simulated: bool
    model: str


# ── Flashcards and notes ──────────────────────────────────────────────────


class FlashcardRequest(BaseModel):
    subject: str = Field(max_length=200)
    chapter: str = Field(max_length=300)
    topics: list[str] = Field(default_factory=list, max_length=30)
    passages: list[Passage] = Field(default_factory=list, max_length=8)
    count: int = Field(default=10, ge=3, le=30)
    language: Language = "bn"
    source_text: str | None = Field(
        default=None, max_length=30_000, description="A note or conversation to make cards from"
    )


class Card(Strict):
    front: str
    back: str
    hint: str
    tag: str


class FlashcardOutput(Strict):
    cards: list[Card]


class FlashcardResult(FlashcardOutput):
    simulated: bool
    model: str


NoteKind = Literal[
    "short", "detailed", "revision", "formula", "definition", "takeaways", "important_questions", "custom"
]


class NoteRequest(BaseModel):
    kind: NoteKind = "short"
    subject: str = Field(default="", max_length=200)
    chapter: str = Field(default="", max_length=300)
    topic: str = Field(default="", max_length=300)
    topics: list[str] = Field(default_factory=list, max_length=30)
    passages: list[Passage] = Field(default_factory=list, max_length=8)
    question_text: str | None = Field(default=None, max_length=8000)
    answer_text: str | None = Field(default=None, max_length=12_000)
    conversation: str | None = Field(default=None, max_length=30_000)
    upload_text: str | None = Field(default=None, max_length=30_000)
    language: Language = "bn"


class NoteOutput(Strict):
    title: str
    html: str


class NoteResult(NoteOutput):
    simulated: bool
    model: str


# ── English writing ───────────────────────────────────────────────────────


class WritingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    kind: str = Field(default="paragraph", max_length=60)
    prompt: str = Field(default="", max_length=1000)
    min_words: int = 0
    max_words: int = 1000


class WritingScores(Strict):
    grammar: int
    vocabulary: int
    structure: int
    task: int


class WritingIssue(Strict):
    text: str
    why: str
    fix: str


class WritingOutput(Strict):
    scores: WritingScores
    overall: int
    issues: list[WritingIssue]
    strengths: list[str]


class WritingResult(WritingOutput):
    simulated: bool
    model: str


# ── Text-to-speech ────────────────────────────────────────────────────────


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2500)
    language: Literal["bn", "en"] = "bn"
    voice: Literal["female", "male"] = "female"


class SpeechResult(BaseModel):
    media_type: str
    data: str = Field(description="Base64 audio bytes")
    simulated: bool
    model: str


# ── Documents (book/PDF ingestion, uploads) ───────────────────────────────

DocumentType = Literal[
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/webp",
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
]


class ExtractRequest(BaseModel):
    media_type: DocumentType
    data: str = Field(description="Base64 file bytes", max_length=80_000_000)
    start_page: int = Field(default=1, ge=1, description="PDF: first page of this batch (1-based)")
    max_pages: int = Field(default=6, ge=1, le=20, description="PDF: pages per batch")
    page_offset: int = Field(default=0, ge=0, description="Added to page numbers (a batch cut from a larger PDF)")
    language: Language = "bn"


class PageText(Strict):
    page: int
    heading: str
    text: str


class ChapterStart(Strict):
    title: str
    page: int


class ExtractOutput(Strict):
    pages: list[PageText]
    chapters: list[ChapterStart]


class ExtractResult(BaseModel):
    page_count: int
    start_page: int
    end_page: int
    pages: list[PageText]
    chapters: list[ChapterStart]
    failed_pages: list[int]
    method: Literal["vision", "text"]
    simulated: bool
    model: str


class ChapterRef(BaseModel):
    id: str = Field(max_length=160)
    title: str = Field(max_length=300)


class QuestionExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    subject: str = Field(default="", max_length=200)
    chapters: list[ChapterRef] = Field(default_factory=list, max_length=80)
    language: Language = "bn"
    max_questions: int = Field(default=40, ge=1, le=80)


class ExtractedQuestion(Strict):
    type: Literal["mcq", "short", "descriptive", "creative", "numerical", "true_false", "fill_blank", "definition"]
    stem: str
    options: list[Option]
    correct_option_id: str
    cq_parts: list[CqPart]
    answer: str
    explanation: str
    difficulty: Literal["easy", "medium", "hard"]
    marks: int
    chapter_id: str


class QuestionExtractOutput(Strict):
    questions: list[ExtractedQuestion]


class QuestionExtractResult(QuestionExtractOutput):
    simulated: bool
    model: str


class ChapterMapRequest(BaseModel):
    """Maps detected chapter headings of a book to the curriculum's chapters."""

    headings: list[ChapterStart] = Field(max_length=200)
    chapters: list[ChapterRef] = Field(max_length=80)


class ChapterMatch(Strict):
    chapter_id: str
    page: int


class ChapterMapOutput(Strict):
    matches: list[ChapterMatch]


class ChapterMapResult(ChapterMapOutput):
    simulated: bool
    model: str


# ── Written-answer grading (exams) ────────────────────────────────────────


class GradeItemInput(BaseModel):
    id: str = Field(max_length=200)
    question: str = Field(max_length=8000)
    model_answer: str = Field(default="", max_length=8000)
    answer: str = Field(default="", max_length=12_000)
    max_marks: float = Field(gt=0, le=100)


class GradeRequest(BaseModel):
    items: list[GradeItemInput] = Field(min_length=1, max_length=30)
    subject: str = Field(default="", max_length=200)
    language: Language = "bn"


class GradedItem(Strict):
    id: str
    marks: float
    feedback: str
    confidence: float


class GradeOutput(Strict):
    items: list[GradedItem]


class GradeResult(GradeOutput):
    simulated: bool
    model: str


# ── Pronunciation (English coach) ─────────────────────────────────────────


class AudioInput(BaseModel):
    media_type: Literal[
        "audio/webm", "audio/ogg", "audio/wav", "audio/mpeg", "audio/mp3", "audio/mp4", "audio/aac", "audio/flac"
    ]
    data: str = Field(description="Base64 audio bytes", max_length=15_000_000)


class PronunciationRequest(BaseModel):
    target: str = Field(min_length=1, max_length=600)
    audio: AudioInput | None = None
    transcript: str | None = Field(default=None, max_length=2000, description="Device speech-to-text, if no audio")


class WordScore(Strict):
    word: str
    ok: bool
    heard: str
    tip: str


class PronunciationOutput(Strict):
    transcript: str
    accuracy: int
    fluency: int
    completeness: int
    words: list[WordScore]
    tips: list[str]


class PronunciationResult(PronunciationOutput):
    score: int
    simulated: bool
    model: str


# ── Study plan ────────────────────────────────────────────────────────────


class PlanChapter(BaseModel):
    id: str = Field(max_length=160)
    subject: str = Field(max_length=200)
    title: str = Field(max_length=300)
    mastery: int = Field(default=0, ge=0, le=100)


class PlanRequest(BaseModel):
    goal: str = Field(default="", max_length=500)
    exam_date: str | None = Field(default=None, max_length=40)
    start_date: str = Field(max_length=40)
    days: int = Field(default=7, ge=1, le=60)
    minutes_per_day: int = Field(default=90, ge=15, le=600)
    weak_chapters: list[PlanChapter] = Field(default_factory=list, max_length=60)
    chapters: list[PlanChapter] = Field(default_factory=list, max_length=120)
    language: Language = "bn"


class PlanTask(Strict):
    date: str
    chapter_id: str
    kind: Literal["read", "practice", "revision", "mock_test", "flashcards"]
    title: str
    minutes: int


class PlanOutput(Strict):
    summary: str
    tasks: list[PlanTask]


class PlanResult(PlanOutput):
    simulated: bool
    model: str
