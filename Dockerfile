FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN pip install --no-cache-dir uv \
    && useradd --create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml uv.lock README.md alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY data ./data
COPY eval ./eval

RUN uv sync --locked --no-dev \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8084

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8084/health', timeout=3)"

CMD ["/app/.venv/bin/uvicorn", "rag_foundry.api.app:app", "--host", "0.0.0.0", "--port", "8084"]
