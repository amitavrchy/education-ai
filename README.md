# ShikkhaAI AI service

All AI code for ShikkhaAI lives here: prompts, model calls and AI-specific validation. The NestJS
backend (`../backend`) owns users, access, quotas and data; it calls this service over HTTP with a shared
key and stores the results. Built with FastAPI and the official Anthropic SDK (Claude, default model
`claude-opus-5-5`).

| Endpoint | What it does | Used by (backend) |
| --- | --- | --- |
| `POST /v1/tutor/answer` | Tutor answer grounded in the textbook passages the backend retrieved; cites them as [n]. JSON, or SSE with `Accept: text/event-stream` (`delta` … `done` \| `error`) | `POST /tutor/:sid/conversations/:id/messages` |
| `POST /v1/evaluate` | Marks a typed or handwritten (image) answer against a rubric: per-criterion marks, total, dimensions, missing points, suggestions | `POST /evaluations/:sid/:id/evaluate` |
| `POST /v1/ocr` | Reads photographed questions/answers (Bangla/English, maths); optionally solves them | `POST /ocr/:sid/solve` |
| `POST /v1/questions/generate` | Drafts MCQ / short / creative (srijonshil) questions from a chapter's passages | `POST /questions/generate` |
| `POST /v1/embed` | Local deterministic embeddings (`hash-v1`, 384 dims) | — (for future vector search) |
| `GET /health` | Liveness + which LLM is active | ops |

Every `/v1` route requires `X-Internal-Key` (= `AI_SERVICE_KEY`, same value as the backend's).
Errors are `{ code, message }` with the backend's codes: `SAFETY_BLOCKED`, `INVALID_IMAGE`,
`FILE_TOO_LARGE`, `NO_ANSWER`, `UPSTREAM_RATE_LIMITED`, `AI_NOT_CONFIGURED`, `VALIDATION`, …

## Run

```bash
cp .env.example .env            # set AI_SERVICE_KEY (32+ chars, same as the backend)
uv sync
uv run python -m uvicorn app.main:app --port 8100
```

Backend `.env`: `AI_PROVIDER=service`, `AI_SERVICE_URL=http://localhost:8100`, `AI_SERVICE_KEY=<same key>`.

`AI_LLM=mock` (default) answers offline and deterministically, flagged `simulated: true` — for development
and tests, no API key or cost. `AI_LLM=anthropic` calls Claude; credentials come from `ANTHROPIC_API_KEY`
(or an `ant auth login` profile).

## How the model is used

- **Grounding:** the backend sends only retrieved passages; the tutor prompt forbids invented sources and the
  service keeps only citations that map to a passage it was given.
- **Structured outputs:** evaluation, OCR and question generation use JSON-schema outputs (Pydantic models),
  then the service re-validates and clamps (marks never exceed the rubric maximum, totals are recomputed).
- **Effort:** `medium` for the tutor (`high` for deep/board/stepwise modes), `high` for marking and question
  writing, `low`/`medium` for OCR. Adaptive thinking is always on for this model.
- **Prompt caching:** system prompts are stable and marked `cache_control`; per-request data goes after them.
- **Refusals:** server-side refusal fallback is on (`AI_REFUSAL_FALLBACK=true`, beta
  `server-side-fallback-2026-07-01`, `fallbacks: "default"`); a final refusal returns `SAFETY_BLOCKED`.
- **Images:** base64 only, signature-checked against the declared type, ≤ `AI_MAX_IMAGE_MB`.
- **Embeddings:** Anthropic has no embeddings endpoint; `hash-v1` keeps retrieval offline-capable and can be
  replaced by a hosted embedding model behind the same `/v1/embed` contract.

## Test

```bash
uv run python -m pytest -q        # 15 tests, mock LLM, no network
uv run python -m ruff check . && uv run python -m ruff format --check .
```

(`python -m …` because Windows Application Control blocks the generated `.exe` launchers on the dev machine.)
