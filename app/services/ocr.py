from app import prompts
from app.llm import LLM
from app.schemas import OcrOutput, OcrRequest, OcrResult, Solution, SolveRequest, SolveResult
from app.services.images import image_blocks


def _mock(req: OcrRequest) -> OcrOutput:
    return OcrOutput(
        readable=True,
        text="[simulated transcription — set AI_LLM=anthropic to read the image]",
        confidence=0.2,
        detected_subject=req.subject_hint or "",
        solution=Solution(
            steps=["(simulated) Read the problem", "(simulated) Apply the formula"],
            answer="—",
            explanation="Offline AI service.",
        )
        if req.solve
        else None,
    )


async def read_image(llm: LLM, req: OcrRequest, max_image_mb: int) -> OcrResult:
    ask = "Transcribe the image(s)." + (
        " Then solve the problem." if req.solve else " Do not solve; solution must be null."
    )
    hint = f" Subject hint: {req.subject_hint}." if req.subject_hint else ""
    content = [
        *image_blocks(req.images, max_image_mb),
        {"type": "text", "text": f"{ask}{hint} Language for the solution: {req.language}."},
    ]
    out = await llm.structured(
        system=prompts.OCR,
        messages=[{"role": "user", "content": content}],
        schema=OcrOutput,
        effort="medium" if req.solve else "low",
        mock=lambda: _mock(req),
    )
    out.confidence = max(0.0, min(1.0, out.confidence))
    if not req.solve:
        out.solution = None
    return OcrResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)


async def solve_text(llm: LLM, req: SolveRequest) -> SolveResult:
    """Solves a typed (or OCR-corrected) problem without an image."""

    def mock() -> Solution:
        return Solution(
            steps=["(simulated) Read the problem", "(simulated) Apply the formula"], answer="—", explanation=""
        )

    hint = f" Subject hint: {req.subject_hint}." if req.subject_hint else ""
    msg = f"Solve this problem.{hint} Language for the solution: {req.language}.\n\n<problem>\n{req.text}\n</problem>"
    out = await llm.structured(
        system=prompts.OCR, messages=[{"role": "user", "content": msg}], schema=Solution, effort="medium", mock=mock
    )
    return SolveResult(**out.model_dump(), simulated=llm.simulated, model=llm.name)
