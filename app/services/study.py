"""Tutor reply (structured), book avatar, voice tutor, audio lessons, flashcards, notes and English
writing feedback. Each feature has a deterministic mock for offline development and tests."""

from __future__ import annotations

import html
import re

from app import prompts
from app.llm import LLM
from app.schemas import (
    AudioLessonOutput,
    AudioLessonRequest,
    AudioLessonResult,
    AudioSegment,
    AvatarOutput,
    AvatarRequest,
    AvatarResult,
    Card,
    FlashcardOutput,
    FlashcardRequest,
    FlashcardResult,
    NoteOutput,
    NoteRequest,
    NoteResult,
    OralScore,
    Passage,
    TutorReply,
    TutorReplyOutput,
    TutorRequest,
    VoiceOutput,
    VoiceRequest,
    VoiceResult,
    WritingIssue,
    WritingOutput,
    WritingRequest,
    WritingResult,
    WritingScores,
)
from app.services import tutor

SIM = "(simulated: offline AI service)"


def _sources(passages: list[Passage]) -> str:
    if not passages:
        return "(no textbook passages)"
    return "\n\n".join(
        f"[{i}] {p.book_title} — {p.chapter_title}, p.{p.page}\n{p.text}" for i, p in enumerate(passages, 1)
    )


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


# ── Tutor ─────────────────────────────────────────────────────────────────


async def tutor_reply(llm: LLM, req: TutorRequest) -> TutorReply:
    def mock() -> TutorReplyOutput:
        return TutorReplyOutput(
            content=tutor.mock_answer(req),
            cited_sources=[1] if req.passages else [],
            follow_ups=["একটি উদাহরণ দাও", "সূত্রটি কী?", "আরও সহজ করে বলো"],
            warnings=[] if req.passages else ["missing_kb"],
            confidence=0.6 if req.passages else 0.3,
        )

    effort = "high" if req.context.mode in {"deep", "board", "stepwise"} else "medium"
    out = await llm.structured(
        system=prompts.TUTOR_REPLY, messages=tutor.messages(req), schema=TutorReplyOutput, effort=effort, mock=mock
    )
    cited: list[str] = []
    for n in [*out.cited_sources, *(int(x) for x in tutor.CITE.findall(out.content))]:
        if 1 <= n <= len(req.passages) and req.passages[n - 1].id not in cited:
            cited.append(req.passages[n - 1].id)
    return TutorReply(
        content=out.content,
        cited_passage_ids=cited,
        follow_ups=out.follow_ups[:3],
        warnings=list(dict.fromkeys(out.warnings)),
        confidence=_clamp(out.confidence),
        grounded=bool(cited),
        simulated=llm.simulated,
        model=llm.name,
    )


# ── Book avatar ───────────────────────────────────────────────────────────


def _avatar_message(req: AvatarRequest) -> str:
    pages = "\n\n".join(f"(page {p.page}) {p.chapter_title} — {p.heading}\n{p.text}" for p in req.pages)
    p = req.persona
    return (
        f"Book: {req.book_title}. You are {req.avatar_name}. Language: {req.language}.\n"
        f"Persona: style={p.style}, answer_length={p.answer_length}, use_examples={p.use_examples}. "
        f"Strict book scope: {req.strict_scope}.\n"
        f"Chapters: {'; '.join(req.chapters) or '-'}\n\n"
        f"<pages>\n{pages or '(no matching pages were found)'}\n</pages>\n\n"
        f"Student: {req.query}"
    )


async def avatar_answer(llm: LLM, req: AvatarRequest) -> AvatarResult:
    def mock() -> AvatarOutput:
        if not req.pages:
            text = f'দুঃখিত, এই প্রশ্নের উত্তর "{req.book_title}" বইয়ে খুঁজে পাইনি। {SIM}'
            return AvatarOutput(text=text, spoken=text, cited_pages=[], grounded="out_of_scope", follow_ups=[])
        best = req.pages[0]
        text = f'{best.text.strip()[:300]}\n\n📖 সূত্র: "{req.book_title}", পৃষ্ঠা {best.page}\n\n{SIM}'
        return AvatarOutput(
            text=text, spoken=best.text.strip()[:300], cited_pages=[best.page], grounded="book", follow_ups=[]
        )

    turns = [{"role": t.role, "content": t.content} for t in req.history if t.content.strip()]
    while turns and turns[0]["role"] == "assistant":
        turns.pop(0)
    out = await llm.structured(
        system=prompts.AVATAR,
        messages=[*turns, {"role": "user", "content": _avatar_message(req)}],
        schema=AvatarOutput,
        effort="low",
        mock=mock,
        fast=True,
    )
    known = {p.page for p in req.pages}
    out.cited_pages = [p for p in dict.fromkeys(out.cited_pages) if p in known]
    if out.grounded == "book" and not out.cited_pages and req.strict_scope:
        out.grounded = "out_of_scope" if not req.pages else "book"
    out.follow_ups = out.follow_ups[:3]
    return AvatarResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)


# ── Voice tutor ───────────────────────────────────────────────────────────


async def voice_reply(llm: LLM, req: VoiceRequest) -> VoiceResult:
    def mock() -> VoiceOutput:
        if req.mode == "oral_exam":
            return VoiceOutput(
                text=f"ভালো চেষ্টা। পরের প্রশ্ন: ত্বরণ কাকে বলে? {SIM}",
                next_question="ত্বরণ কাকে বলে?",
                score=OralScore(got=1, max=3),
            )
        return VoiceOutput(text=f"ভালো প্রশ্ন। সহজ করে বলি: {req.text[:80]}। {SIM}", next_question="", score=None)

    history = "\n".join(f"{t.speaker}: {t.text}" for t in req.turns[-10:])
    msg = (
        f"Mode: {req.mode}. Language: {req.language}. Subject: {req.subject or '-'}.\n"
        f"Current oral question: {req.oral_question or '-'}\n"
        f"Conversation so far:\n{history or '-'}\n\nStudent just said: {req.text}"
    )
    out = await llm.structured(
        system=prompts.VOICE, messages=_user(msg), schema=VoiceOutput, effort="low", mock=mock, fast=True
    )
    if req.mode != "oral_exam":
        out.score, out.next_question = None, ""
    elif not req.oral_question:
        out.score = None
    elif out.score:
        out.score.max = max(1, min(3, out.score.max))
        out.score.got = max(0, min(out.score.max, out.score.got))
    out.text = re.sub(r"[*_#`$]", "", out.text)
    return VoiceResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)


# ── Audio lesson ──────────────────────────────────────────────────────────


async def audio_lesson(llm: LLM, req: AudioLessonRequest) -> AudioLessonResult:
    def mock() -> AudioLessonOutput:
        segs = [AudioSegment(title="ভূমিকা", text=f"আজ আমরা {req.chapter} অধ্যায় নিয়ে শুনব। {SIM}")]
        segs += [AudioSegment(title=t, text=f"{t} এই অধ্যায়ের একটি গুরুত্বপূর্ণ ধারণা।") for t in req.topics[:4]]
        segs.append(AudioSegment(title="সারাংশ", text="প্রতিটি ধারণার একটি উদাহরণ মনে রাখো।"))
        return AudioLessonOutput(title=f"{req.chapter} — অডিও লেসন", segments=segs)

    msg = (
        f"Subject: {req.subject}. Chapter: {req.chapter}. Topics: {'; '.join(req.topics) or '-'}.\n"
        f"Length: about {req.minutes} minutes. Language: {req.language}.\n\n<sources>\n{_sources(req.passages)}\n</sources>"
    )
    out = await llm.structured(
        system=prompts.AUDIO_LESSON, messages=_user(msg), schema=AudioLessonOutput, effort="medium", mock=mock
    )
    for s in out.segments:
        s.text = re.sub(r"[*_#`$]", "", s.text)
    out.segments = [s for s in out.segments if s.text.strip()][:20]
    return AudioLessonResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)


# ── Flashcards ────────────────────────────────────────────────────────────


async def flashcards(llm: LLM, req: FlashcardRequest) -> FlashcardResult:
    def mock() -> FlashcardOutput:
        topics = req.topics or [req.chapter]
        return FlashcardOutput(
            cards=[
                Card(front=f"{t} কাকে বলে?", back=f"{t}: সংজ্ঞা, উদাহরণ ও প্রয়োগ। {SIM}", hint="", tag=t[:20])
                for t in topics[: req.count]
            ]
        )

    msg = (
        f"Subject: {req.subject}. Chapter: {req.chapter}. Topics: {'; '.join(req.topics) or '-'}.\n"
        f"Make {req.count} cards. Language: {req.language}.\n\n<sources>\n{_sources(req.passages)}\n</sources>"
        + (
            f"\n\nMake the cards from this material:\n<material>\n{req.source_text}\n</material>"
            if req.source_text
            else ""
        )
    )
    out = await llm.structured(
        system=prompts.FLASHCARDS, messages=_user(msg), schema=FlashcardOutput, effort="medium", mock=mock
    )
    seen: set[str] = set()
    cards = []
    for c in out.cards:
        key = c.front.strip().lower()
        if c.front.strip() and c.back.strip() and key not in seen:
            seen.add(key)
            cards.append(c)
    return FlashcardResult(cards=cards[: req.count], simulated=llm.simulated, model=llm.name)


# ── Notes ─────────────────────────────────────────────────────────────────

ALLOWED_TAGS = re.compile(r"</?(?!(?:h2|h3|p|ul|ol|li|strong|em|code|br)\b)[a-zA-Z][^>]*>")


async def note(llm: LLM, req: NoteRequest) -> NoteResult:
    heading = req.topic or req.chapter or "নোট"

    def mock() -> NoteOutput:
        items = "".join(f"<li>{html.escape(t)}</li>" for t in (req.topics or [heading]))
        return NoteOutput(
            title=f"{heading}", html=f"<h2>{html.escape(heading)}</h2><ul>{items}</ul><p><em>{SIM}</em></p>"
        )

    parts = [
        f"Kind: {req.kind}. Language: {req.language}.",
        f"Subject: {req.subject or '-'}. Chapter: {req.chapter or '-'}.",
    ]
    if req.topic:
        parts.append(f"Topic: {req.topic}.")
    if req.topics:
        parts.append(f"Chapter topics: {'; '.join(req.topics)}.")
    if req.question_text:
        parts.append(f"<question>\n{req.question_text}\n</question>\n<answer>\n{req.answer_text or ''}\n</answer>")
    if req.conversation:
        parts.append(f"<conversation>\n{req.conversation}\n</conversation>")
    if req.upload_text:
        parts.append(f"<uploaded_text>\n{req.upload_text}\n</uploaded_text>")
    parts.append(f"<sources>\n{_sources(req.passages)}\n</sources>")
    out = await llm.structured(
        system=prompts.NOTES, messages=_user("\n".join(parts)), schema=NoteOutput, effort="medium", mock=mock
    )
    # Only simple formatting tags reach the student's notes (the web sanitises again on render).
    out.html = ALLOWED_TAGS.sub("", out.html)
    out.title = out.title.strip()[:120] or heading
    return NoteResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)


# ── English writing ───────────────────────────────────────────────────────


async def writing_feedback(llm: LLM, req: WritingRequest) -> WritingResult:
    words = len(req.text.split())

    def mock() -> WritingOutput:
        base = 60 if words >= req.min_words else 45
        return WritingOutput(
            scores=WritingScores(grammar=base, vocabulary=base, structure=base, task=base),
            overall=base,
            issues=[] if words >= req.min_words else [WritingIssue(text="", why="Too short", fix="Write more.")],
            strengths=[f"{words} words {SIM}"],
        )

    msg = (
        f"Task kind: {req.kind}. Prompt: {req.prompt or '-'}. Word range: {req.min_words}-{req.max_words}. "
        f"The student wrote {words} words.\n\n<writing>\n{req.text}\n</writing>"
    )
    out = await llm.structured(
        system=prompts.WRITING, messages=_user(msg), schema=WritingOutput, effort="medium", mock=mock, fast=True
    )
    s = out.scores
    for k in ("grammar", "vocabulary", "structure", "task"):
        setattr(s, k, int(_clamp(getattr(s, k), 0, 100)))
    out.overall = round((s.grammar + s.vocabulary + s.structure + s.task) / 4)
    out.issues = out.issues[:8]
    return WritingResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)
