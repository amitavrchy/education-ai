from app import prompts
from app.llm import LLM
from app.schemas import CqPart, GeneratedQuestion, GeneratedSet, GenerateRequest, GenerateResult, Option

LABELS = ["ক", "খ", "গ", "ঘ"]
LEVELS = ["knowledge", "comprehension", "application", "higher_order"]


def _mock(req: GenerateRequest) -> GeneratedSet:
    qs = []
    for n in range(1, req.count + 1):
        base = dict(
            stem=f"(simulated) {req.chapter} — প্রশ্ন {n}",
            answer="—",
            explanation="Offline AI service draft.",
            difficulty="medium" if req.difficulty == "mixed" else req.difficulty,
            source_passage_ids=[],
        )
        if req.type == "mcq":
            qs.append(
                GeneratedQuestion(
                    type="mcq",
                    options=[Option(id=i, text=f"বিকল্প {i}") for i in "abcd"],
                    correct_option_id="a",
                    cq_parts=[],
                    marks=1,
                    **base,
                )
            )
        elif req.type == "short":
            qs.append(GeneratedQuestion(type="short", options=[], correct_option_id="", cq_parts=[], marks=2, **base))
        else:
            parts = [
                CqPart(
                    label=LABELS[i], level=LEVELS[i], question=f"(simulated) অংশ {LABELS[i]}", answer="—", marks=i + 1
                )
                for i in range(4)
            ]  # type: ignore[arg-type]
            qs.append(
                GeneratedQuestion(type="creative", options=[], correct_option_id="", cq_parts=parts, marks=10, **base)
            )
    return GeneratedSet(questions=qs)


def _clean(out: GeneratedSet, req: GenerateRequest) -> GeneratedSet:
    """Keep only well-formed questions of the requested type (a reviewer still checks every draft)."""
    allowed = {p.id for p in req.passages}
    keep = []
    for q in out.questions[: req.count]:
        if q.type != req.type:
            continue
        if q.type == "mcq" and (len(q.options) != 4 or q.correct_option_id not in {o.id for o in q.options}):
            continue
        if q.type == "creative" and len(q.cq_parts) != 4:
            continue
        q.source_passage_ids = [i for i in q.source_passage_ids if i in allowed]
        keep.append(q)
    return GeneratedSet(questions=keep)


async def generate(llm: LLM, req: GenerateRequest) -> GenerateResult:
    sources = "\n\n".join(
        f"(id: {p.id}) {p.book_title} — {p.chapter_title}, p.{p.page}\n{p.text}" for p in req.passages
    )
    text = (
        f"Write {req.count} {req.type} question(s), difficulty: {req.difficulty}, language: {req.language}.\n"
        f"Level: {req.level_code}. Subject: {req.subject}. Chapter: {req.chapter}. Topic: {req.topic or '-'}.\n\n"
        f"<sources>\n{sources or '(none)'}\n</sources>"
    )
    out = await llm.structured(
        system=prompts.QUESTION_WRITER,
        messages=[{"role": "user", "content": text}],
        schema=GeneratedSet,
        effort="high",
        mock=lambda: _mock(req),
    )
    return GenerateResult(**_clean(out, req).model_dump(), simulated=llm.simulated, model=llm.name)
