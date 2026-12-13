# Hybrid RAG Knowledge Assistant

Корпоративный AI-ассистент для поиска и ответов по технической и регламентной базе знаний (**PDF**, **Markdown**, **TXT**, **URL**) с гибридным поиском, локальным реранкингом, строгим контролем галлюцинаций и потоковой выдачей ответов (SSE).

Проект спроектирован с акцентом на продакшен-надёжность: изоляцию секретов, инкрементальное обновление версий документов, предсказуемую работу с лимитами LLM API и автоматическую оценку качества (**Evals**) в CI.

---

## Ключевые возможности

* **Гибридный поиск (Hybrid Search):** параллельный семантический поиск (**Qdrant + FastEmbed**) и лексический поиск (**BM25** для точных кодов ошибок, артикулов и версий) с объединением через **RRF (Reciprocal Rank Fusion)** и финальным отбором локальным **Cross-Encoder Reranker** (`Top-20 → Top-5`).
* **Локальные эмбеддинги и реранкинг:** векторные представления и переранжирование выполняются локально на CPU без расхода баланса внешнего API.
* **Structure-Aware чанкинг и версионность:** сохранение иерархии заголовков (хлебных крошек), бережная нарезка Markdown-таблиц с дублированием шапки и инкрементальный upsert по `doc_id` + `SHA-256` (устаревшие чанки удаляются из обоих индексов при обновлении документа).
* **Оркестрация на LangGraph:** условный `Query Rewrite` только при наличии истории диалога, детерминированный отказ (`refuse`) *до вызова генеративной LLM*, если лучший `rerank_score` ниже порога, и строгая опора на найденные источники со сносками `[1][2]`.
* **Устойчивый клиент LLM:** совместимость с **LimitDeckAI Balance API** (и любым OpenAI-совместимым шлюзом / `Ollama` / `vLLM`), ограничение параллелизма (`asyncio.Semaphore`), единый `Idempotency-Key` для non-streaming ретраев, выделенная обработка `HTTP 402` и `HTTP 409`, SSE-стриминг с замером `TTFT`.

---

## Архитектура системы

Запрос проходит через изолированный многослойный конвейер:

1. **Тонкий клиент (`ui/app.py`, Streamlit):** общается исключительно с FastAPI по HTTP (`BACKEND_URL`), не импортирует модули бэкенда и не имеет доступа к `.env` с ключами.
2. **API-шлюз (`src/api/main.py`, FastAPI):** присваивает `X-Trace-ID`, применяет rate limiting, валидирует размер (`max_bytes + 1`) и тип загружаемых файлов, отдаёт `/query` и потоковый `/query/stream` (SSE).
3. **Индексация (`src/ingestion/`):** `UnifiedDocumentLoader` (PyMuPDF, Markdown + YAML frontmatter, SSRF-защищённый URL-загрузчик на `trafilatura`) → `StructureAwareChunker` → `IngestionPipeline` (атомарное обновление Qdrant, BM25 и реестра).
4. **Поиск (`src/retrieval/`):** параллельный `QdrantVectorStore` + `BM25Index` (с фильтром `is_active=True`) → `rrf_fuse` → `LocalCrossEncoderReranker`.
5. **Генерация и валидация (`src/generation/`):** `RAGService` (`RAGPipeline` на LangGraph) → статический системный промпт в начале префикса для **Prompt Caching** → `AsyncLLMClient` → `ResponseValidator`.

### Структура репозитория

```text
hybrid-rag-assistant/
├── .env.example                 # Шаблон переменных окружения без секретов
├── .dockerignore                # Исключает .env, .venv, data/storage и локальные отчёты
├── pyproject.toml               # Зависимости (Python 3.12, uv, ruff, pytest)
├── uv.lock                      # Зафиксированные зависимости для воспроизводимого CI/Docker
├── Dockerfile                   # Сборка контейнера через uv (non-root appuser)
├── docker-compose.yml           # Раздельный запуск api (с .env) и ui (без секретов)
├── .github/workflows/ci.yml     # CI: ruff check/format + pytest (без траты баланса API)
├── data/
│   └── sample_docs/             # Демо-документы (PDF-руководство, регламент v1/v2, заметки)
├── src/
│   ├── config.py                # Pydantic Settings + SecretStr + fail-fast валидация
│   ├── schemas.py               # Контракты данных между слоями
│   ├── telemetry.py             # Структурированное JSON-логирование с trace_id
│   ├── container.py             # Сборка зависимостей (AppServices)
│   ├── ingestion/               # loaders.py, chunker.py, pipeline.py
│   ├── retrieval/               # vector_store.py, bm25_index.py, reranker.py, hybrid.py
│   ├── generation/              # prompts.py, llm_client.py, validator.py, rag_graph.py
│   └── api/main.py              # FastAPI: /health, /llm/check, /stats, /ingest/*, /query*
├── ui/app.py                    # Веб-интерфейс Streamlit
├── eval/                        # golden_dataset.json, run_eval.py
└── tests/                       # 33 unit- и интеграционных теста с моками LLM
```

---

## Безопасность (Defense in Depth)

* **Изоляция секретов:** `LLM_API_KEY` хранится только на стороне бэкенда, обёрнут в `SecretStr` и не передаётся в контейнер UI. Сырые ошибки SDK нормализуются в контролируемые исключения без утечки заголовков и стектрейсов.
* **Защита от SSRF при загрузке URL:** разрешены только `http`/`https`, выполняется DNS-резолв с блокировкой приватных, loopback, link-local (включая metadata `169.254.169.254`) и зарезервированных IPv4/IPv6 сетей **на каждом шаге редиректа**, с ограничением тела ответа (`10 МБ`).
* **Защита от Prompt Injection и утечек:** документы в `<sources>` и вопрос в `<user_question>` изолированы с XML-экранированием. После генерации `ResponseValidator` проверяет валидность номеров сносок `[1..N]` и блокирует ответ при обнаружении `canary_token` или шаблонов API-ключей.
* **Контроль бюджета и сбоев:** отказ до вызова LLM при низком `rerank_score`; `Idempotency-Key` сохраняется между ретраями одного non-streaming запроса; `HTTP 402` (недостаточно баланса) и `HTTP 409` (конфликт идемпотентности) не попадают в слепые повторы.

---

## Быстрый старт

### 1. Локальный запуск через `uv`

```bash
cp .env.example .env
uv venv --python 3.12 .venv
uv sync --dev
```

Откройте `.env` и впишите реальный ключ `LLM_API_KEY` и `LLM_MODEL` (или установите `LLM_PROVIDER_MODE=local` для работы через локальную `Ollama`).

Запустите бэкенд и UI в двух терминалах:
```powershell
# Терминал 1: FastAPI (Swagger: http://localhost:8000/docs)
.\.venv\Scripts\uvicorn.exe src.api.main:app --host 0.0.0.0 --port 8000

# Терминал 2: Streamlit UI (http://localhost:8501)
$env:BACKEND_URL="http://localhost:8000"
.\.venv\Scripts\streamlit.exe run ui/app.py
```

### 2. Запуск в Docker Compose

```bash
docker compose up --build -d
docker compose ps
```

Контейнер `api` получает `.env`, а контейнер `ui` запускается в режиме Zero-Trust без секретов после прохождения healthcheck.

---

## Тестирование и оценка качества (Evals)

### Линтер и unit-тесты (без обращений к внешним API)

```bash
uv run ruff check src ui eval tests
uv run ruff format --check src ui eval tests
uv run pytest -v tests/
```

### Бенчмарк качества (`eval/run_eval.py`)

```bash
# 1. Бесплатный локальный прогон ретривера с CI-порогом
uv run python -m eval.run_eval --min-recall 0.85

# 2. Полный прогон с генерацией, проверкой сносок и LLM-судьёй (учёт 30 RPM)
uv run python -m eval.run_eval --with-generation --with-judge --rpm-delay 2.2
```

#### Замер локального бенчмарка (`eval/golden_dataset.json`, 10 кейсов по 5 категориям)

Локальные модели на CPU: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + `BAAI/bge-reranker-v2-m3-int8`.

| Режим поиска | Кейсов | Context Recall@5 | MRR@5 | Refusal | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 7 | 100.0% | 1.000 | — | 8 / 556 |
| `hybrid_rrf` | 7 | 100.0% | 1.000 | — | 8 / 556 |
| `hybrid_rerank` | 7 | 100.0% | 1.000 | 100.0% | 7333 / 8367 |
