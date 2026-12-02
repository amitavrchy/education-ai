"""Exam answer grading, English pronunciation scoring and study plans."""

from __future__ import annotations

import base64
import binascii
import re
from datetime import date, timedelta

from app import prompts
from app.llm import LLM, LLMError
from app.schemas import (
    GradedItem,
    GradeOutput,
    GradeRequest,
    GradeResult,
    PlanOutput,
    PlanRequest,
    PlanResult,
    PlanTask,
    PronunciationOutput,
    PronunciationRequest,
    PronunciationResult,
    WordScore,
)

WORD = re.compile(r"[A-Za-z']+|[ঀ-৿]+")


def _half(x: float) -> float:
    return round(x * 2) / 2


async def grade(llm: LLM, req: GradeRequest) -> GradeResult:
    def mock() -> GradeOutput:
        items = []
        for it in req.items:
            model = {w for w in WORD.findall(it.model_answer.lower()) if len(w) > 2}
            mine = {w for w in WORD.findall(it.answer.lower()) if len(w) > 2}
            ratio = min(1.0, len(model & mine) / max(3, len(model) * 0.6)) if it.answer.strip() else 0.0
            items.append(GradedItem(id=it.id, marks=_half(it.max_marks * ratio), feedback="", confidence=0.3))
        return GradeOutput(items=items)

    body = "\n\n".join(
        f'<item id="{it.id}" max_marks="{it.max_marks:g}">\n<question>\n{it.question}\n</question>\n'
        f"<model_answer>\n{it.model_answer or '-'}\n</model_answer>\n<student_answer>\n{it.answer or '(blank)'}\n"
        "</student_answer>\n</item>"
        for it in req.items
    )
    out = await llm.structured(
        system=prompts.GRADER,
        messages=[{"role": "user", "content": f"Subject: {req.subject or '-'}. Language: {req.language}.\n\n{body}"}],
        schema=GradeOutput,
        effort="medium",
        mock=mock,
    )
    limits = {it.id: it for it in req.items}
    by_id = {g.id: g for g in out.items if g.id in limits}
    items = []
    for it in req.items:
        g = by_id.get(it.id) or GradedItem(id=it.id, marks=0, feedback="", confidence=0)
        if not it.answer.strip():
            g.marks = 0
        g.marks = max(0.0, min(_half(g.marks), it.max_marks))
        g.confidence = max(0.0, min(1.0, g.confidence))
        items.append(g)
    return GradeResult(items=items, simulated=llm.simulated, model=llm.name)


def _words(s: str) -> list[str]:
    return WORD.findall(s)


async def pronunciation(llm: LLM, req: PronunciationRequest) -> PronunciationResult:
    if req.audio is None and not (req.transcript or "").strip():
        raise LLMError("NO_ANSWER", 422)
    target = _words(req.target)

    def mock() -> PronunciationOutput:
        heard = [w.lower() for w in _words(req.transcript or "")]
        words = [
            WordScore(word=w, ok=w.lower() in heard, heard=w if w.lower() in heard else "", tip="") for w in target
        ]
        ok = sum(w.ok for w in words)
        pct = round(100 * ok / max(1, len(target)))
        return PronunciationOutput(
            transcript=req.transcript or "", accuracy=pct, fluency=70, completeness=pct, words=words, tips=[]
        )

    content: list[dict] = []
    if req.audio is not None:
        try:
            raw = base64.b64decode(req.audio.data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise LLMError("INVALID_FILE", 422) from error
        if len(raw) < 200:
            raise LLMError("INVALID_FILE", 422)
        mt = "audio/mp3" if req.audio.media_type == "audio/mpeg" else req.audio.media_type
        content.append({"type": "audio", "source": {"media_type": mt, "data": req.audio.data}})
        ask = "The recording above is the student reading the target sentence."
    else:
        ask = f"Speech-recogniser transcript of the student: {req.transcript}"
    content.append({"type": "text", "text": f"Target sentence: {req.target}\n{ask}"})
    out = await llm.structured(
        system=prompts.PRONUNCIATION,
        messages=[{"role": "user", "content": content}],
        schema=PronunciationOutput,
        effort="low",
        mock=mock,
    )
    for k in ("accuracy", "fluency", "completeness"):
        setattr(out, k, max(0, min(100, getattr(out, k))))
    score = round(out.accuracy * 0.6 + out.fluency * 0.2 + out.completeness * 0.2)
    return PronunciationResult(**out.model_dump(), score=score, simulated=llm.simulated, model=llm.name)


async def plan(llm: LLM, req: PlanRequest) -> PlanResult:
    pool = req.weak_chapters + [c for c in req.chapters if c.id not in {w.id for w in req.weak_chapters}]
    if not pool:
        raise LLMError("VALIDATION", 422)
    start = date.fromisoformat(req.start_date[:10])

    def mock() -> PlanOutput:
        tasks = []
        for d in range(req.days):
            c = pool[d % len(pool)]
            day = (start + timedelta(days=d)).isoformat()
            tasks.append(PlanTask(date=day, chapter_id=c.id, kind="read", title=c.title, minutes=req.minutes_per_day))
        return PlanOutput(summary="", tasks=tasks)

    def line(c) -> str:
        return f"- {c.id}: {c.subject} — {c.title} (mastery {c.mastery}%)"

    msg = (
        f"Goal: {req.goal or '-'}. Exam date: {req.exam_date or 'none'}. Start: {start.isoformat()}. "
        f"Days: {req.days}. Minutes per day: {req.minutes_per_day}. Language: {req.language}.\n\n"
        f"Weak chapters:\n{chr(10).join(map(line, req.weak_chapters)) or '-'}\n\n"
        f"Other chapters:\n{chr(10).join(line(c) for c in req.chapters if c not in req.weak_chapters) or '-'}"
    )
    out = await llm.structured(
        system=prompts.PLANNER,
        messages=[{"role": "user", "content": msg}],
        schema=PlanOutput,
        effort="medium",
        mock=mock,
    )
    ids = {c.id for c in pool}
    last = start + timedelta(days=req.days - 1)
    tasks = []
    for t in out.tasks:
        try:
            d = date.fromisoformat(t.date[:10])
        except ValueError:
            continue
        if t.chapter_id in ids and start <= d <= last:
            t.date = d.isoformat()
            t.minutes = max(10, min(t.minutes, req.minutes_per_day))
            tasks.append(t)
    tasks.sort(key=lambda t: t.date)
    return PlanResult(summary=out.summary, tasks=tasks, simulated=llm.simulated, model=llm.name)
