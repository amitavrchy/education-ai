import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.llm import LLMError, build_llm
from app.routers.api import router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("shikkhaai.ai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.llm = build_llm(settings)
    log.info("AI service ready: llm=%s", settings.ai_llm)
    yield


app = FastAPI(title="ShikkhaAI AI service", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(LLMError)
async def llm_error(_: Request, error: LLMError):
    if error.status >= 500:
        log.warning("LLM error %s: %s", error.code, error)
    return JSONResponse(status_code=error.status, content={"code": error.code, "message": error.code})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, error: RequestValidationError):
    errors: dict[str, list[str]] = {}
    for e in error.errors():
        errors.setdefault(".".join(str(p) for p in e["loc"][1:]) or "body", []).append(e["msg"])
    return JSONResponse(status_code=422, content={"code": "VALIDATION", "message": "VALIDATION", "errors": errors})


@app.get("/health")
async def health(request: Request):
    s = request.app.state.settings
    model = {"anthropic": s.ai_model, "gemini": s.gemini_model}.get(s.ai_llm, "mock")
    return {"status": "ok", "llm": s.ai_llm, "model": model}
