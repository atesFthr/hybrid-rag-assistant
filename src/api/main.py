"""FastAPI REST & SSE gateway with RBAC, trace_id, rate limiting, refunds, and logging."""

import asyncio
import json
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.container import AppServices, build_services
from src.generation.llm_client import (
    IdempotencyConflictError,
    InsufficientBalanceError,
    LLMClientError,
)
from src.generation.rag_graph import extract_used_citations, summarize_used_chunks
from src.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RefundRequestCreate,
    RefundTicket,
    RoleInfoResponse,
    StatsResponse,
    UserRole,
)
from src.telemetry import configure_logging, log_event

ALLOWED_EXTENSIONS = frozenset({".pdf", ".md", ".markdown", ".txt"})
VALID_ROLES: frozenset[str] = frozenset({"admin", "seller", "buyer"})
ServicesFactory = Callable[[Settings], AppServices]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    qdrant_ready: bool
    bm25_ready: bool
    llm_gateway_reachable: bool | None = None
    active_model: str
    log_file: str


class UrlIngestRequest(BaseModel):
    """Payload for indexing a public web page."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=1000)
    doc_id: str | None = Field(default=None, min_length=1, max_length=128)
    version: str = Field(default="1.0", min_length=1, max_length=32)
    is_active: bool = True


class RefundCreateResponse(BaseModel):
    """Response returned when creating a refund ticket."""

    ticket: RefundTicket
    idempotent_replay: bool = False


class SlidingWindowRateLimiter:
    """Thread/async-safe per-client sliding window rate limiter."""

    def __init__(self, max_requests: int, window_sec: float = 60.0) -> None:
        self._max_requests = max_requests
        self._window_sec = window_sec
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window_sec
        async with self._lock:
            bucket = self._buckets[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                return False
            bucket.append(now)
            return True


def _get_trace_id(request: Request) -> str:
    return getattr(request.state, "trace_id", uuid.uuid4().hex[:12])


def get_services(request: Request) -> AppServices:
    """Resolve AppServices from FastAPI application state."""
    return request.app.state.services


def get_actor_role(request: Request) -> UserRole:
    """Extract and validate caller role from X-User-Role header (defaults to least-privilege buyer)."""
    raw_role = (request.headers.get("X-User-Role") or "buyer").strip().lower()
    if raw_role not in VALID_ROLES:
        trace_id = _get_trace_id(request)
        log_event(trace_id, "rbac_invalid_role", role=raw_role, path=request.url.path)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Неизвестная роль '{raw_role}'. Допустимые роли: admin, seller, buyer.",
        )
    return raw_role  # type: ignore[return-value]


def require_roles(*allowed_roles: UserRole) -> Callable[[Request], UserRole]:
    """Dependency enforcing backend RBAC independently of UI or LLM."""
    allowed_set = frozenset(allowed_roles)

    def _checker(request: Request) -> UserRole:
        role = get_actor_role(request)
        if role not in allowed_set:
            trace_id = _get_trace_id(request)
            log_event(
                trace_id,
                "rbac_denied",
                role=role,
                required=sorted(allowed_set),
                path=request.url.path,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Недостаточно прав для роли '{role}'. "
                    f"Требуется одна из ролей: {', '.join(sorted(allowed_set))}."
                ),
            )
        return role

    return _checker


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


def create_app(
    services_override: AppServices | None = None,
    *,
    settings: Settings | None = None,
    services_factory: ServicesFactory | None = None,
    check_llm_on_startup: bool = False,
) -> FastAPI:
    """Create configured FastAPI application instance."""
    active_settings = (
        services_override.settings
        if services_override is not None
        else (settings or get_settings())
    )
    rate_limiter = SlidingWindowRateLimiter(max_requests=active_settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app_instance.state, "services") or app_instance.state.services is None:
            factory = services_factory or (lambda cfg: build_services(settings=cfg))
            app_instance.state.services = services_override or factory(active_settings)

        svc: AppServices = app_instance.state.services
        configure_logging(svc.settings.log_file_path)
        if check_llm_on_startup:
            try:
                svc.available_models = await svc.llm_client.check_connection()
            except LLMClientError:
                svc.available_models = []
        try:
            yield
        finally:
            svc.langfuse_tracer.shutdown()
            close_llm = getattr(svc.llm_client, "close", None)
            if callable(close_llm):
                await close_llm()
            close_vs = getattr(svc.vector_store, "close", None)
            if callable(close_vs):
                close_vs()

    app = FastAPI(
        title="Hybrid RAG Knowledge Assistant API",
        version="1.1.0",
        description="Production Hybrid RAG API with RBAC, Refunds HITL, and JSONL Logging.",
        lifespan=lifespan,
    )
    if services_override is not None:
        app.state.services = services_override
        configure_logging(services_override.settings.log_file_path)

    @app.middleware("http")
    async def trace_and_rate_limit_middleware(request: Request, call_next: Any) -> Any:
        trace_id = request.headers.get("X-Trace-ID") or uuid.uuid4().hex[:12]
        request.state.trace_id = trace_id

        if request.url.path not in {"/health", "/stats", "/llm/check", "/auth/me"}:
            client_key = request.headers.get("X-Client-ID") or (
                request.client.host if request.client else "unknown"
            )
            if not await rate_limiter.allow(client_key):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "detail": "Превышен лимит запросов к серверу. Повторите позже.",
                        "trace_id": trace_id,
                    },
                    headers={"X-Trace-ID": trace_id},
                )

        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace_id
        return response

    @app.exception_handler(InsufficientBalanceError)
    async def handle_insufficient_balance(
        request: Request,
        exc: InsufficientBalanceError,
    ) -> JSONResponse:
        trace_id = _get_trace_id(request)
        log_event(trace_id, "insufficient_balance", status_code=402)
        return JSONResponse(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            content={"error": "insufficient_balance", "detail": str(exc), "trace_id": trace_id},
        )

    @app.exception_handler(IdempotencyConflictError)
    async def handle_idempotency_conflict(
        request: Request,
        exc: IdempotencyConflictError,
    ) -> JSONResponse:
        trace_id = _get_trace_id(request)
        log_event(trace_id, "idempotency_conflict", status_code=409)
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"error": "idempotency_conflict", "detail": str(exc), "trace_id": trace_id},
        )

    @app.exception_handler(LLMClientError)
    async def handle_llm_client_error(request: Request, exc: LLMClientError) -> JSONResponse:
        trace_id = _get_trace_id(request)
        http_status = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if exc.status_code == 429
            else status.HTTP_502_BAD_GATEWAY
        )
        log_event(trace_id, "llm_upstream_error", status_code=exc.status_code)
        return JSONResponse(
            status_code=http_status,
            content={
                "error": "llm_upstream_error",
                "detail": str(exc),
                "retryable": exc.retryable,
                "trace_id": trace_id,
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "trace_id": _get_trace_id(request)},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": "Некорректные параметры запроса.",
                "trace_id": _get_trace_id(request),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        trace_id = _get_trace_id(request)
        log_event(trace_id, "unhandled_error", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "detail": "Внутренняя ошибка сервера.",
                "trace_id": trace_id,
            },
        )

    @app.get("/health", response_model=HealthResponse)
    async def health(
        svc: Annotated[AppServices, Depends(get_services)],
        check_llm: bool = False,
    ) -> HealthResponse:
        """Check storage readiness and optionally ping GET /v1/models without spending balance."""
        cfg = svc.settings
        qdrant_ready = cfg.qdrant_path.exists()
        bm25_ready = cfg.bm25_path.parent.exists()

        gateway_ok: bool | None = None
        if check_llm:
            try:
                await svc.llm_client.check_connection()
                gateway_ok = True
            except LLMClientError:
                gateway_ok = False

        overall = "ok" if (qdrant_ready and bm25_ready and gateway_ok is not False) else "degraded"
        active_model = cfg.ollama_model if cfg.llm_provider == "ollama" else cfg.llm_model
        return HealthResponse(
            status=overall,
            qdrant_ready=qdrant_ready,
            bm25_ready=bm25_ready,
            llm_gateway_reachable=gateway_ok,
            active_model=active_model,
            log_file=str(cfg.log_file_path),
        )

    @app.get("/auth/me", response_model=RoleInfoResponse)
    async def auth_me(role: Annotated[UserRole, Depends(get_actor_role)]) -> RoleInfoResponse:
        """Return effective RBAC capabilities for current X-User-Role header."""
        return RoleInfoResponse(
            role=role,
            can_ingest=(role == "admin"),
            can_create_refunds=(role in {"seller", "admin"}),
            can_query=True,
            can_view_logs=(role == "admin"),
        )

    @app.get("/llm/check")
    async def llm_check(
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> dict[str, object]:
        """Free check of API key validity and model catalog availability."""
        models = await svc.llm_client.check_connection()
        active_model = (
            svc.settings.ollama_model
            if svc.settings.llm_provider == "ollama"
            else svc.settings.llm_model
        )
        return {
            "ok": True,
            "active_model": active_model,
            "model_available": active_model in models,
            "models_count": len(models),
        }

    @app.get("/stats", response_model=StatsResponse)
    async def stats(svc: Annotated[AppServices, Depends(get_services)]) -> StatsResponse:
        cfg = svc.settings
        if cfg.llm_provider == "ollama":
            configured = bool(cfg.ollama_model)
            active_model = cfg.ollama_model
        else:
            key = cfg.llm_api_key.get_secret_value().strip()
            configured = bool(
                key
                and key != "ldai_replace_with_your_key"
                and key != "ldai_your_secret_key_here"
                and cfg.llm_model
                and cfg.llm_model != "replace-with-model-id-from-catalog"
            )
            active_model = cfg.llm_model if configured else "not_configured"
        return StatsResponse(
            documents_count=svc.ingestion.documents_count(),
            active_documents_count=svc.ingestion.active_documents_count(),
            chunks_count=svc.vector_store.count(),
            llm_provider=cfg.llm_provider,
            llm_model=active_model,
            llm_model_configured=configured,
            embedding_model=cfg.embedding_model,
            reranker_model=cfg.reranker_model,
            langfuse_enabled=svc.langfuse_tracer.enabled,
        )

    @app.post("/ingest/file", response_model=IngestResponse)
    async def ingest_file(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        role: Annotated[UserRole, Depends(require_roles("admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
        doc_id: Annotated[str | None, Form()] = None,
        version: Annotated[str | None, Form()] = None,
        is_active: Annotated[bool | None, Form()] = None,
    ) -> IngestResponse:
        trace_id = _get_trace_id(request)
        filename = Path(file.filename or "upload.txt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Неподдерживаемый формат ({suffix}). Разрешены: PDF, MD, TXT.",
            )

        max_bytes = svc.settings.max_upload_mb * 1024 * 1024
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Файл превышает лимит {svc.settings.max_upload_mb} МБ.",
            )
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Загруженный файл пуст.",
            )

        try:
            res = await svc.ingestion.ingest_bytes(
                filename=filename,
                raw_bytes=raw_bytes,
                doc_id=doc_id,
                version=version,
                is_active=is_active,
            )
            log_event(
                trace_id,
                "ingest_file",
                role=role,
                doc_id=res.doc_id,
                status=res.status,
                chunks=res.chunks_added,
            )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/ingest/url", response_model=IngestResponse)
    async def ingest_url(
        request: Request,
        payload: UrlIngestRequest,
        role: Annotated[UserRole, Depends(require_roles("admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> IngestResponse:
        trace_id = _get_trace_id(request)
        try:
            res = await svc.ingestion.ingest(
                payload.url,
                doc_id=payload.doc_id,
                version=payload.version,
                is_active=payload.is_active,
            )
            log_event(
                trace_id,
                "ingest_url",
                role=role,
                doc_id=res.doc_id,
                status=res.status,
                chunks=res.chunks_added,
            )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ошибка загрузки страницы: {type(exc).__name__}",
            ) from exc

    def _list_sample_files() -> list[Path] | None:
        sample_dir = Path("data/sample_docs")
        if not sample_dir.exists():
            return None
        return [
            p
            for p in sorted(sample_dir.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    @app.post("/ingest/sample", response_model=list[IngestResponse])
    async def ingest_sample_docs(
        request: Request,
        role: Annotated[UserRole, Depends(require_roles("admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> list[IngestResponse]:
        trace_id = _get_trace_id(request)
        files = await asyncio.to_thread(_list_sample_files)
        if files is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Папка data/sample_docs не найдена.",
            )
        results: list[IngestResponse] = []
        for path in files:
            results.append(await svc.ingestion.ingest(str(path)))
        log_event(trace_id, "ingest_sample", role=role, files_count=len(results))
        return results

    @app.post("/returns", response_model=RefundCreateResponse)
    async def create_refund_request(
        request: Request,
        payload: RefundRequestCreate,
        role: Annotated[UserRole, Depends(require_roles("seller", "admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> RefundCreateResponse:
        """Create refund ticket (allowed for seller/admin; blocked 403 for buyer)."""
        trace_id = _get_trace_id(request)
        header_idem = request.headers.get("Idempotency-Key")
        ticket, is_replay = await asyncio.to_thread(
            svc.refunds.create_ticket,
            payload,
            actor_role=role,
            header_idempotency_key=header_idem,
        )
        log_event(
            trace_id,
            "refund_create",
            role=role,
            ticket_id=ticket.ticket_id,
            status=ticket.status,
            requires_hitl=ticket.requires_hitl,
            replay=is_replay,
        )
        return RefundCreateResponse(ticket=ticket, idempotent_replay=is_replay)

    @app.get("/returns", response_model=list[RefundTicket])
    async def list_refund_requests(
        _role: Annotated[UserRole, Depends(require_roles("seller", "admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> list[RefundTicket]:
        """List submitted refund requests (allowed for seller/admin)."""
        return await asyncio.to_thread(svc.refunds.list_tickets)

    def _read_recent_logs(log_path: Path, limit: int) -> list[dict[str, Any]]:
        if not log_path.exists():
            return []
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return list(reversed(out))

    @app.get("/logs/recent")
    async def recent_logs(
        _role: Annotated[UserRole, Depends(require_roles("admin"))],
        svc: Annotated[AppServices, Depends(get_services)],
        limit: int = 50,
    ) -> dict[str, Any]:
        """Inspect recent structured JSON logs (admin only)."""
        capped = max(1, min(limit, 200))
        entries = await asyncio.to_thread(_read_recent_logs, svc.settings.log_file_path, capped)
        return {"log_file": str(svc.settings.log_file_path), "entries": entries}

    def _resolve_session_and_user(
        request: Request,
        role: UserRole,
        explicit_session_id: str | None = None,
    ) -> tuple[str | None, str]:
        session_id = (
            explicit_session_id
            or request.headers.get("X-Session-ID")
            or request.headers.get("X-Client-ID")
        )
        client_id = request.headers.get("X-Client-ID") or (
            request.client.host if request.client else "unknown"
        )
        return session_id, f"{role}:{client_id}"

    @app.post("/feedback", response_model=FeedbackResponse)
    async def submit_feedback(
        request: Request,
        payload: FeedbackRequest,
        role: Annotated[UserRole, Depends(require_roles("admin", "seller", "buyer"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> FeedbackResponse:
        """Persist user satisfaction score (+1 / -1) in JSONL logs and Langfuse."""
        session_id, _ = _resolve_session_and_user(request, role, payload.session_id)
        log_event(
            payload.trace_id,
            "user_feedback",
            role=role,
            session_id=session_id,
            score=payload.score,
            comment=payload.comment or "",
        )
        synced = await asyncio.to_thread(
            svc.langfuse_tracer.record_user_feedback,
            app_trace_id=payload.trace_id,
            score=float(payload.score),
            comment=payload.comment,
            role=role,
            session_id=session_id,
        )
        return FeedbackResponse(ok=True, trace_id=payload.trace_id, langfuse_synced=synced)

    @app.post("/query", response_model=QueryResponse)
    async def query_rag(
        request: Request,
        payload: QueryRequest,
        role: Annotated[UserRole, Depends(require_roles("admin", "seller", "buyer"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> QueryResponse:
        trace_id = _get_trace_id(request)
        session_id, user_id = _resolve_session_and_user(request, role, payload.session_id)
        log_event(trace_id, "query_start", role=role, session_id=session_id)
        try:
            return await svc.rag.answer_query(
                payload,
                trace_id=trace_id,
                role=role,
                session_id=session_id,
                user_id=user_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/query/stream")
    async def query_rag_stream(
        request: Request,
        payload: QueryRequest,
        role: Annotated[UserRole, Depends(require_roles("admin", "seller", "buyer"))],
        svc: Annotated[AppServices, Depends(get_services)],
    ) -> StreamingResponse:
        trace_id = _get_trace_id(request)
        session_id, user_id = _resolve_session_and_user(request, role, payload.session_id)
        log_event(trace_id, "stream_start", role=role, session_id=session_id)
        try:
            (
                tid,
                citations,
                refused,
                rewritten_query,
                chunk_stream,
            ) = await svc.rag.prepare_and_stream(
                payload,
                trace_id=trace_id,
                role=role,
                session_id=session_id,
                user_id=user_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        async def event_generator() -> AsyncIterator[str]:
            yield _format_sse(
                "metadata",
                {
                    "trace_id": tid,
                    "citations": [c.model_dump() for c in citations],
                    "refused": refused,
                    "rewritten_query": rewritten_query,
                },
            )

            accumulated: list[str] = []
            try:
                async for item in chunk_stream:
                    if item.kind == "done":
                        full_text = "".join(accumulated)
                        if refused:
                            validated_text, warnings, blocked = full_text, [], False
                        else:
                            val_res = svc.rag.validator.validate(
                                full_text, max_source_id=len(citations)
                            )
                            validated_text = val_res.answer
                            warnings = val_res.warnings
                            blocked = val_res.blocked

                        done_payload = {
                            "trace_id": tid,
                            "blocked": blocked,
                            "validated_answer": validated_text,
                            "validation_warnings": warnings,
                            "metrics": {
                                "ttft_ms": int(item.ttft_ms) if item.ttft_ms is not None else None,
                                "total_ms": int(item.total_ms or 0),
                                "prompt_tokens": item.prompt_tokens,
                                "completion_tokens": item.completion_tokens,
                                "total_tokens": item.total_tokens,
                            },
                        }
                        used_ids = (
                            []
                            if (refused or blocked)
                            else extract_used_citations(validated_text, len(citations))
                        )
                        used_chunks = summarize_used_chunks(citations, used_ids)
                        log_event(
                            tid,
                            "stream_complete",
                            role=role,
                            refused=refused or blocked,
                            used_citations=used_ids,
                            used_chunks=used_chunks,
                            total_ms=item.total_ms,
                            ttft_ms=item.ttft_ms,
                            warnings=warnings,
                        )
                        svc.rag.finalize_stream_trace(
                            tid,
                            answer=validated_text,
                            refused=refused or blocked,
                            used_citations=used_ids,
                            warnings=warnings,
                            prompt_tokens=item.prompt_tokens,
                            completion_tokens=item.completion_tokens,
                        )
                        yield _format_sse("done", done_payload)
                    elif item.text:
                        accumulated.append(item.text)
                        yield _format_sse("token", {"text": item.text})
            except InsufficientBalanceError as exc:
                log_event(tid, "stream_402", role=role)
                svc.rag.finalize_stream_trace(tid, answer="", refused=False, error="HTTP 402")
                yield _format_sse(
                    "error",
                    {
                        "code": 402,
                        "error": "insufficient_balance",
                        "detail": str(exc),
                        "trace_id": tid,
                    },
                )
            except IdempotencyConflictError as exc:
                log_event(tid, "stream_409", role=role)
                svc.rag.finalize_stream_trace(tid, answer="", refused=False, error="HTTP 409")
                yield _format_sse(
                    "error",
                    {
                        "code": 409,
                        "error": "idempotency_conflict",
                        "detail": str(exc),
                        "trace_id": tid,
                    },
                )
            except LLMClientError as exc:
                log_event(tid, "stream_llm_error", role=role, status_code=exc.status_code)
                svc.rag.finalize_stream_trace(
                    tid, answer="", refused=False, error=f"LLMClientError({exc.status_code})"
                )
                yield _format_sse(
                    "error",
                    {
                        "code": exc.status_code or 502,
                        "error": "llm_upstream_error",
                        "detail": str(exc),
                        "trace_id": tid,
                    },
                )
            except Exception as exc:
                log_event(tid, "stream_error", role=role, error_type=type(exc).__name__)
                svc.rag.finalize_stream_trace(
                    tid, answer="", refused=False, error=type(exc).__name__
                )
                yield _format_sse(
                    "error",
                    {
                        "code": 500,
                        "error": "internal_server_error",
                        "detail": "Внутренняя ошибка сервера.",
                        "trace_id": tid,
                    },
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Trace-ID": tid,
            },
        )

    return app


app = create_app()
