import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.llm import LLM, LLMError, Usage
from app.schemas import (
    EmbedRequest,
    EmbedResult,
    EvaluateRequest,
    EvaluationResult,
    GenerateRequest,
    GenerateResult,
    OcrRequest,
    OcrResult,
    TutorAnswer,
    TutorRequest,
)
from app.security import require_internal_key
from app.services import embeddings, evaluation, ocr, questions, tutor

router = APIRouter(prefix="/v1", dependencies=[Depends(require_internal_key)])


def get_llm(request: Request) -> LLM:
    return request.app.state.llm


def max_mb(request: Request) -> int:
    return request.app.state.settings.ai_max_image_mb


@router.post("/tutor/answer", response_model=TutorAnswer)
async def tutor_answer(req: TutorRequest, request: Request, llm: LLM = Depends(get_llm)):
    """Grounded tutor answer. JSON by default; server-sent events with `Accept: text/event-stream`
    (events: delta {text} … done {TutorAnswer + usage} | error {code})."""
    usage = Usage()
    if "text/event-stream" not in request.headers.get("accept", ""):
        content = "".join([c async for c in tutor.stream_answer(llm, req, usage)])
        return TutorAnswer(
            content=content,
            cited_passage_ids=tutor.cited_ids(req, content),
            grounded=bool(req.passages),
            simulated=llm.simulated,
            model=llm.name,
        )

    async def events() -> AsyncIterator[str]:
        parts: list[str] = []
        try:
            async for chunk in tutor.stream_answer(llm, req, usage):
                parts.append(chunk)
                yield f"event: delta\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            content = "".join(parts)
            done = TutorAnswer(
                content=content,
                cited_passage_ids=tutor.cited_ids(req, content),
                grounded=bool(req.passages),
                simulated=llm.simulated,
                model=llm.name,
            )
            yield f"event: done\ndata: {json.dumps({**done.model_dump(), 'usage': usage.__dict__}, ensure_ascii=False)}\n\n"
        except LLMError as error:
            yield f"event: error\ndata: {json.dumps({'code': error.code})}\n\n"

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate(req: EvaluateRequest, llm: LLM = Depends(get_llm), mb: int = Depends(max_mb)):
    """Marks a typed or handwritten (image) answer against a rubric. AI estimate for teacher review."""
    return await evaluation.evaluate(llm, req, mb)


@router.post("/ocr", response_model=OcrResult)
async def read(req: OcrRequest, llm: LLM = Depends(get_llm), mb: int = Depends(max_mb)):
    """Transcribes photographed questions/answers; optionally solves the problem."""
    return await ocr.read_image(llm, req, mb)


@router.post("/questions/generate", response_model=GenerateResult)
async def generate(req: GenerateRequest, llm: LLM = Depends(get_llm)):
    """Drafts practice questions (MCQ / short / creative) for reviewer approval."""
    return await questions.generate(llm, req)


@router.post("/embed", response_model=EmbedResult)
async def embed(req: EmbedRequest):
    return EmbedResult(
        model=embeddings.MODEL, dimensions=embeddings.DIMENSIONS, vectors=[embeddings.embed(t) for t in req.texts]
    )
