# syntax=docker/dockerfile:1
# Production image for the ShikkhaAI AI service (FastAPI). Build: docker build -t shikkhaai-ai .
# Runs on the VPS next to the API (education-backend/docker-compose.prod.yml, service "ai").
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY app ./app

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" AI_PORT=8100
WORKDIR /app
RUN useradd --system --create-home app
COPY --from=build --chown=app:app /app /app
USER app
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=4).status == 200 else 1)"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${AI_PORT} --proxy-headers"]
