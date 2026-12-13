# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS base

# Копируем статический бинарник uv из официального образа (версия совпадает с uv.lock)
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME="/app/.cache/huggingface" \
    FASTEMBED_CACHE_PATH="/app/.cache/fastembed"

WORKDIR /app

# Системные зависимости (минимально необходимые для ONNX/FastEmbed на CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Устанавливаем зависимости отдельным слоем для кэширования Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Копируем исходный код и демо-документы
COPY src ./src
COPY ui ./ui
COPY eval ./eval
COPY data/sample_docs ./data/sample_docs

# Создаём непривилегированного пользователя и выдаём права на директории данных и кэша
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/storage /app/.cache/huggingface /app/.cache/fastembed \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
