from app import prompts
from app.llm import LLM, LLMError
from app.schemas import CriterionScore, Dimensions, EvaluateRequest, EvaluationOutput, EvaluationResult
from app.services.images import image_blocks


def _rubric(req: EvaluateRequest) -> list[tuple[str, float, str]]:
    if req.rubric:
        return [(c.criterion, c.marks, c.description) for c in req.rubric]
    return [("সামগ্রিক উত্তর", req.max_marks, "Overall correctness and completeness")]


def _mock(req: EvaluateRequest) -> EvaluationOutput:
    text = (req.answer_text or "").strip()
    model_words = {w for w in req.model_answer.lower().split() if len(w) > 2}
    mine = {w for w in text.lower().split() if len(w) > 2}
    ratio = (len(model_words & mine) / max(4, len(model_words) * 0.6)) if text else 0.0
    ratio = min(1.0, ratio)
    scores = [
        CriterionScore(criterion=c, max=m, awarded=round(m * ratio * 2) / 2, comment="Simulated estimate")
        for c, m, _ in _rubric(req)
    ]
    total = sum(s.awarded for s in scores)
    pct = int(ratio * 100)
    return EvaluationOutput(
        transcribed_text=text or "[image answer — transcription needs AI_LLM=anthropic]",
        rubric=scores,
        total_marks=total,
        dimensions=Dimensions(concept=pct, calculation=pct, presentation=min(100, pct + 10)),
        missing_points=[] if ratio > 0.7 else ["মডেল উত্তরের কিছু মূল পয়েন্ট নেই"],
        suggestions=["মডেল উত্তরের সাথে মিলিয়ে দেখো।"],
        confidence=0.3,
    )


def _clamp(out: EvaluationOutput, req: EvaluateRequest) -> EvaluationOutput:
    """Never trust model arithmetic: clamp each criterion to its max and recompute the total."""
    limits = {c: m for c, m, _ in _rubric(req)}
    for s in out.rubric:
        s.max = limits.get(s.criterion, s.max)
        s.awarded = max(0.0, min(s.awarded, s.max))
    out.total_marks = min(req.max_marks, round(sum(s.awarded for s in out.rubric) * 2) / 2)
    for k in ("concept", "calculation", "presentation"):
        setattr(out.dimensions, k, max(0, min(100, getattr(out.dimensions, k))))
    out.confidence = max(0.0, min(1.0, out.confidence))
    return out


async def evaluate(llm: LLM, req: EvaluateRequest, max_image_mb: int) -> EvaluationResult:
    if not req.images and not (req.answer_text or "").strip():
        raise LLMError("NO_ANSWER", 422)
    rubric = "\n".join(f"- {c} (max {m}): {d}" for c, m, d in _rubric(req))
    text = (
        f"Language for comments: {req.language}. Maximum marks: {req.max_marks}.\n\n"
        f"<question>\n{req.question_text}\n</question>\n\n<model_answer>\n{req.model_answer or '-'}\n</model_answer>\n\n"
        f"<rubric>\n{rubric}\n</rubric>\n\n"
        + (
            f"<student_answer>\n{req.answer_text}\n</student_answer>"
            if req.answer_text
            else "The student's answer is in the images above."
        )
    )
    content = [*image_blocks(req.images, max_image_mb), {"type": "text", "text": text}]
    out = await llm.structured(
        system=prompts.EVALUATOR,
        messages=[{"role": "user", "content": content}],
        schema=EvaluationOutput,
        effort="high",
        mock=lambda: _mock(req),
    )
    out = _clamp(out, req)
    return EvaluationResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)
