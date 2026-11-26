import re
from collections.abc import AsyncIterator

from app import prompts
from app.llm import LLM, Usage
from app.schemas import TutorRequest

CITE = re.compile(r"\[(\d{1,2})\]")


def user_message(req: TutorRequest) -> str:
    ctx = req.context
    sources = "\n\n".join(
        f"[{i}] {p.book_title} — {p.chapter_title}, p.{p.page}\n{p.text}" for i, p in enumerate(req.passages, start=1)
    )
    return (
        f"Level: {ctx.level_code}, class {ctx.grade}. Subject: {ctx.subject or '-'}. Chapter: {ctx.chapter or '-'}.\n"
        f"Teaching mode: {ctx.mode}. Language: {ctx.language}.\n\n"
        f"<sources>\n{sources or '(no textbook sources were found for this question)'}\n</sources>\n\n"
        f"Student's question: {req.query}"
    )


def messages(req: TutorRequest) -> list[dict]:
    turns = [{"role": t.role, "content": t.content} for t in req.history if t.content.strip()]
    # The API needs alternating turns starting with the user; drop a leading assistant turn.
    while turns and turns[0]["role"] == "assistant":
        turns.pop(0)
    return [*turns, {"role": "user", "content": user_message(req)}]


def mock_answer(req: TutorRequest) -> str:
    if not req.passages:
        return (
            "পাঠ্যবইয়ের কোনো উৎসে এই প্রশ্নের উত্তর পাওয়া যায়নি। (simulated: offline AI service — "
            "set AI_LLM=anthropic for real answers.)"
        )
    p = req.passages[0]
    return f"{p.text.strip()[:400]} [1]\n\n(simulated: offline AI service — set AI_LLM=anthropic for real answers.)"


def cited_ids(req: TutorRequest, content: str) -> list[str]:
    ids: list[str] = []
    for n in CITE.findall(content):
        i = int(n) - 1
        if 0 <= i < len(req.passages) and req.passages[i].id not in ids:
            ids.append(req.passages[i].id)
    return ids


async def stream_answer(llm: LLM, req: TutorRequest, usage: Usage) -> AsyncIterator[str]:
    effort = "high" if req.context.mode in {"deep", "board", "stepwise"} else "medium"
    async for chunk in llm.stream_text(
        system=prompts.TUTOR, messages=messages(req), effort=effort, mock_text=mock_answer(req), usage=usage
    ):
        yield chunk
