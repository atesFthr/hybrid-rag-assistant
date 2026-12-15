"""Optional Langfuse v5 OpenTelemetry observability adapter (fail-safe No-Op when disabled)."""

from __future__ import annotations

import contextlib
import logging
import threading
from datetime import UTC, datetime
from typing import Any

from langfuse import Langfuse, propagate_attributes

from src.config import Settings
from src.telemetry import _redact_obj

logger = logging.getLogger("hybrid_rag.langfuse")


def _mask_payload(data: Any, **_kwargs: Any) -> Any:
    """Mask accidental API key patterns before spans leave the backend."""
    return _redact_obj(data)


def _ascii_attr(value: str | None) -> str | None:
    """Ensure trace attributes conform to Langfuse US-ASCII <= 200 chars constraint."""
    if not value:
        return None
    cleaned = value.strip().encode("ascii", "ignore").decode("ascii").strip()[:200]
    return cleaned or None


def _propagate_ctx(
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if sid := _ascii_attr(session_id):
        kwargs["session_id"] = sid
    if uid := _ascii_attr(user_id):
        kwargs["user_id"] = uid
    if tags:
        clean_tags = [t for item in tags if (t := _ascii_attr(item))]
        if clean_tags:
            kwargs["tags"] = clean_tags
    if not kwargs:
        return contextlib.nullcontext()
    return propagate_attributes(**kwargs)


class LangfuseTraceSession:
    """Handle for a single RAG request trace with nested spans and generations."""

    def __init__(
        self,
        *,
        tracer: LangfuseTracer,
        app_trace_id: str,
        root_span: Any | None,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        self._tracer = tracer
        self.app_trace_id = app_trace_id
        self._root = root_span
        self._session_id = session_id
        self._user_id = user_id
        self._tags = tags
        self._gen: Any | None = None
        self._ttft_recorded = False

    def _attr_ctx(self) -> Any:
        return _propagate_ctx(
            session_id=self._session_id,
            user_id=self._user_id,
            tags=self._tags,
        )

    @property
    def active(self) -> bool:
        return self._root is not None

    def record_rewrite(
        self,
        *,
        model: str,
        input_prompt: str,
        rewritten_query: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        if self._root is None:
            return
        try:
            with self._attr_ctx():
                obs = self._root.start_observation(
                    name="query_rewrite",
                    as_type="generation",
                    model=model,
                    input=input_prompt,
                    output=rewritten_query,
                    usage_details={
                        "input": prompt_tokens,
                        "output": completion_tokens,
                    },
                )
            obs.end()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse record_rewrite skipped: %s", type(exc).__name__)

    def record_retrieval(
        self,
        *,
        query: str,
        candidates: list[dict[str, object]],
        passed_confidence_gate: bool,
        rerank_min_score: float,
    ) -> None:
        if self._root is None:
            return
        try:
            with self._attr_ctx():
                ret = self._root.start_observation(
                    name="hybrid_retrieve",
                    as_type="retriever",
                    input={"query": query},
                    output={"candidates": candidates},
                )
            ret.end()

            top_score = (
                max((float(c.get("rerank_score", 0.0)) for c in candidates), default=0.0)
                if candidates
                else 0.0
            )
            with self._attr_ctx():
                guard = self._root.start_observation(
                    name="confidence_gate",
                    as_type="guardrail",
                    input={"rerank_min_score": rerank_min_score, "top_rerank_score": top_score},
                    output={"passed": passed_confidence_gate},
                    level="DEFAULT" if passed_confidence_gate else "WARNING",
                )
            guard.end()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse record_retrieval skipped: %s", type(exc).__name__)

    def start_generation(
        self,
        *,
        model: str,
        system_prompt: str,
        dynamic_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        if self._root is None:
            return
        try:
            with self._attr_ctx():
                self._gen = self._root.start_observation(
                    name="rag_generate",
                    as_type="generation",
                    model=model,
                    model_parameters={
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    input=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": dynamic_prompt},
                    ],
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse start_generation skipped: %s", type(exc).__name__)
            self._gen = None

    def mark_first_token(self) -> None:
        if self._gen is None or self._ttft_recorded:
            return
        try:
            self._gen.update(completion_start_time=datetime.now(UTC))
            self._ttft_recorded = True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse mark_first_token skipped: %s", type(exc).__name__)

    def finish_generation(
        self,
        *,
        output_text: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        warnings: list[str] | None = None,
        blocked: bool = False,
    ) -> None:
        if self._gen is None:
            return
        try:
            self._gen.update(
                output=output_text,
                usage_details={
                    "input": prompt_tokens,
                    "output": completion_tokens,
                },
                metadata={
                    "blocked": blocked,
                    "validation_warnings": warnings or [],
                },
                level="WARNING" if (blocked or warnings) else "DEFAULT",
            )
            self._gen.end()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse finish_generation skipped: %s", type(exc).__name__)
        finally:
            self._gen = None

    def finish(
        self,
        *,
        answer: str,
        refused: bool,
        used_citations: list[int] | None = None,
        warnings: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        if self._root is None:
            return
        try:
            if self._gen is not None:
                self._gen.update(
                    level="ERROR" if error else "DEFAULT",
                    status_message=error,
                )
                self._gen.end()
                self._gen = None

            self._root.update(
                output={
                    "answer": answer,
                    "refused": refused,
                    "used_citations": used_citations or [],
                    "warnings": warnings or [],
                },
                level="ERROR" if error else ("WARNING" if refused else "DEFAULT"),
                status_message=error,
            )
            self._root.score_trace(
                name="refused",
                value=1.0 if refused else 0.0,
                data_type="NUMERIC",
            )
            self._root.end()
            self._tracer.flush_async()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse finish skipped: %s", type(exc).__name__)


class LangfuseTracer:
    """Thread-safe wrapper over Langfuse v5 SDK; becomes a No-Op when disabled."""

    def __init__(self, settings: Settings, *, client_override: Any | None = None) -> None:
        self._settings = settings
        self._client: Any | None = client_override
        self._init_lock = threading.Lock()
        self._disabled = not settings.is_langfuse_active() and client_override is None

    @property
    def enabled(self) -> bool:
        return not self._disabled

    def _get_client(self) -> Any | None:
        if self._disabled:
            return None
        if self._client is not None:
            return self._client
        with self._init_lock:
            if self._client is None and not self._disabled:
                try:
                    self._client = Langfuse(
                        public_key=self._settings.langfuse_public_key.strip(),
                        secret_key=self._settings.langfuse_secret_key.get_secret_value().strip(),
                        base_url=self._settings.langfuse_base_url.strip(),
                        mask=_mask_payload,
                        environment="development",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse init failed (%s); falling back to No-Op.", exc)
                    self._disabled = True
                    return None
        return self._client

    def check_auth(self) -> bool:
        client = self._get_client()
        if client is None:
            return False
        try:
            return bool(client.auth_check())
        except Exception:  # noqa: BLE001
            return False

    def start_trace(
        self,
        *,
        app_trace_id: str,
        question: str,
        role: str = "buyer",
        endpoint: str = "/query",
        session_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
    ) -> LangfuseTraceSession:
        client = self._get_client()
        if client is None:
            return LangfuseTraceSession(
                tracer=self,
                app_trace_id=app_trace_id,
                root_span=None,
                session_id=session_id,
                user_id=user_id,
                tags=tags,
            )
        effective_tags = tags if tags is not None else [f"role:{role}"]
        try:
            otel_tid = Langfuse.create_trace_id(seed=app_trace_id)
            with _propagate_ctx(
                session_id=session_id,
                user_id=user_id,
                tags=effective_tags,
            ):
                root = client.start_observation(
                    trace_context={"trace_id": otel_tid},
                    name="rag_query",
                    as_type="span",
                    input={"question": question},
                    metadata={
                        "app_trace_id": app_trace_id,
                        "role": role,
                        "endpoint": endpoint,
                        **({"session_id": sid} if (sid := _ascii_attr(session_id)) else {}),
                    },
                )
            return LangfuseTraceSession(
                tracer=self,
                app_trace_id=app_trace_id,
                root_span=root,
                session_id=session_id,
                user_id=user_id,
                tags=effective_tags,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse start_trace skipped: %s", type(exc).__name__)
            return LangfuseTraceSession(tracer=self, app_trace_id=app_trace_id, root_span=None)

    def record_user_feedback(
        self,
        *,
        app_trace_id: str,
        score: float,
        comment: str | None = None,
        role: str = "buyer",
        session_id: str | None = None,
    ) -> bool:
        client = self._get_client()
        if client is None:
            return False
        try:
            otel_tid = Langfuse.create_trace_id(seed=app_trace_id)
            client.create_score(
                trace_id=otel_tid,
                session_id=_ascii_attr(session_id),
                name="user_feedback",
                value=float(score),
                data_type="NUMERIC",
                comment=comment or f"role={role}",
            )
            client.flush()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse record_user_feedback skipped: %s", type(exc).__name__)
            return False

    def flush(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.flush()

    def flush_async(self) -> None:
        if self._client is None:
            return
        threading.Thread(target=self.flush, daemon=True).start()

    def shutdown(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.flush()
                self._client.shutdown()
