import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.llm import LLM, LLMError, Usage
from app.schemas import (
    AudioLessonRequest,
    AudioLessonResult,
    AvatarRequest,
    AvatarResult,
    ChapterMapRequest,
    ChapterMapResult,
    EmbedRequest,
    EmbedResult,
    EvaluateRequest,
    EvaluationResult,
    ExtractRequest,
    ExtractResult,
    FlashcardRequest,
    FlashcardResult,
    GenerateRequest,
    GenerateResult,
    GradeRequest,
    GradeResult,
    NoteRequest,
    NoteResult,
    OcrRequest,
    OcrResult,
    PlanRequest,
    PlanResult,
    PronunciationRequest,
    PronunciationResult,
    QuestionExtractRequest,
    QuestionExtractResult,
    SolveRequest,
    SolveResult,
    SpeechRequest,
    SpeechResult,
    TutorAnswer,
    TutorReply,
    TutorRequest,
    VoiceRequest,
    VoiceResult,
    WritingRequest,
    WritingResult,
)
from app.security import require_internal_key
from app.services import assess, documents, embeddings, evaluation, ocr, questions, speech, study, tutor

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


@router.post("/solve", response_model=SolveResult)
async def solve(req: SolveRequest, llm: LLM = Depends(get_llm)):
    """Step-by-step solution of a typed problem (e.g. an OCR transcription the student corrected)."""
    return await ocr.solve_text(llm, req)


@router.post("/questions/generate", response_model=GenerateResult)
async def generate(req: GenerateRequest, llm: LLM = Depends(get_llm)):
    """Drafts practice questions (MCQ / short / creative) for reviewer approval."""
    return await questions.generate(llm, req)


@router.post("/tutor/respond", response_model=TutorReply)
async def tutor_respond(req: TutorRequest, llm: LLM = Depends(get_llm)):
    """Grounded tutor answer with follow-up questions, warnings and confidence (structured JSON)."""
    return await study.tutor_reply(llm, req)


@router.post("/avatar/answer", response_model=AvatarResult)
async def avatar_answer(req: AvatarRequest, llm: LLM = Depends(get_llm)):
    """Book avatar: answers only from the given pages of one textbook (text + speakable version)."""
    return await study.avatar_answer(llm, req)


@router.post("/voice/reply", response_model=VoiceResult)
async def voice_reply(req: VoiceRequest, llm: LLM = Depends(get_llm)):
    """Voice tutor / oral exam turn: short speakable reply (the client does speech-to-text and TTS)."""
    return await study.voice_reply(llm, req)


@router.post("/audio/lesson", response_model=AudioLessonResult)
async def audio_lesson(req: AudioLessonRequest, llm: LLM = Depends(get_llm)):
    """Podcast-style lesson script in spoken segments (played with the device's TTS)."""
    return await study.audio_lesson(llm, req)


@router.post("/study/flashcards", response_model=FlashcardResult)
async def make_flashcards(req: FlashcardRequest, llm: LLM = Depends(get_llm)):
    return await study.flashcards(llm, req)


@router.post("/study/notes", response_model=NoteResult)
async def make_note(req: NoteRequest, llm: LLM = Depends(get_llm)):
    return await study.note(llm, req)


@router.post("/english/writing", response_model=WritingResult)
async def english_writing(req: WritingRequest, llm: LLM = Depends(get_llm)):
    return await study.writing_feedback(llm, req)


@router.post("/tts", response_model=SpeechResult)
async def tts(req: SpeechRequest, request: Request):
    """Speech for the book avatar, voice tutor and audio lessons (WAV, base64)."""
    return await speech.synthesize(request.app.state.settings, getattr(request.app.state, "http", None), req)


@router.post("/embed", response_model=EmbedResult)
async def embed(req: EmbedRequest, llm: LLM = Depends(get_llm)):
    """Gemini embeddings when AI_LLM=gemini; otherwise the offline `hash-v1` vectors."""
    embedder = getattr(llm, "embed", None)
    if embedder is not None:
        vectors = await embedder(req.texts, embeddings.DIMENSIONS)
        return EmbedResult(model=f"gemini:{embeddings.DIMENSIONS}", dimensions=embeddings.DIMENSIONS, vectors=vectors)
    return EmbedResult(
        model=embeddings.MODEL, dimensions=embeddings.DIMENSIONS, vectors=[embeddings.embed(t) for t in req.texts]
    )


@router.post("/documents/extract", response_model=ExtractResult)
async def extract_document(req: ExtractRequest, llm: LLM = Depends(get_llm)):
    """Text of a PDF page batch, a photo, or a Word/Excel/text file (pages + detected chapter starts)."""
    return await documents.extract(llm, req)


@router.post("/documents/questions", response_model=QuestionExtractResult)
async def extract_questions(req: QuestionExtractRequest, llm: LLM = Depends(get_llm)):
    """Questions found in a document's text, mapped to the given chapters (question-bank import)."""
    return await documents.extract_questions(llm, req)


@router.post("/documents/chapters", response_model=ChapterMapResult)
async def map_chapters(req: ChapterMapRequest, llm: LLM = Depends(get_llm)):
    """Maps a book's detected chapter headings to curriculum chapter ids (with start pages)."""
    return await documents.map_chapters(llm, req)


@router.post("/grade", response_model=GradeResult)
async def grade(req: GradeRequest, llm: LLM = Depends(get_llm)):
    """Marks written exam answers against their model answers (batch)."""
    return await assess.grade(llm, req)


@router.post("/english/pronunciation", response_model=PronunciationResult)
async def pronunciation(req: PronunciationRequest, llm: LLM = Depends(get_llm)):
    """Scores a recording (or transcript) of the student reading a sentence, word by word."""
    return await assess.pronunciation(llm, req)


@router.post("/study/plan", response_model=PlanResult)
async def study_plan(req: PlanRequest, llm: LLM = Depends(get_llm)):
    """Day-by-day study plan weighted towards weak chapters."""
    return await assess.plan(llm, req)


@router.get("/usage")
async def usage(days: int = 30):
    """AI calls, tokens and TTS seconds per day (cost tracking)."""
    from app import usage_log

    return {"days": usage_log.summary(max(1, min(days, 365)))}
