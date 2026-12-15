"""Async OpenAI-compatible LLM transport tuned for LimitDeckAI Balance API."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam

from src.config import Settings


class LLMClientError(Exception):
    """Базовая ошибка транспортного слоя без утечки ключей и сырых заголовков."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class InsufficientBalanceError(LLMClientError):
    """HTTP 402: недостаточно баланса с учётом активного резерва LimitDeckAI."""

    def __init__(self, message: str = "Недостаточно баланса на API-ключе LimitDeckAI.") -> None:
        super().__init__(message, retryable=False, status_code=402)


class IdempotencyConflictError(LLMClientError):
    """HTTP 409: конфликт Idempotency-Key (запрос в работе, изменено тело или повтор SSE)."""

    def __init__(self, message: str = "Конфликт Idempotency-Key на стороне API.") -> None:
        super().__init__(message, retryable=False, status_code=409)


@dataclass(slots=True)
class CompletionResult:
    """Результат не-потокового вызова LLM с замером времени и токенов."""

    content: str
    model: str
    idempotency_key: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class StreamEvent:
    """Событие потоковой генерации токенов."""

    kind: str  # "delta" | "done"
    text: str = ""
    ttft_ms: float | None = None
    total_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMClientProtocol(Protocol):
    """Protocol allowing clean mocking of AsyncLLMClient in unit tests."""

    async def check_connection(self) -> list[str]: ...

    async def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> CompletionResult: ...

    async def stream_tokens(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]: ...


class AsyncLLMClient:
    """Асинхронный клиент для LimitDeckAI / OpenAI-совместимых API и Ollama."""

    # 402 (баланс) и 409 (конфликт идемпотентности) намеренно исключены из ретраев
    _RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        if settings.llm_provider == "ollama":
            base_url = settings.ollama_base_url
            api_key_value = "ollama"
        else:
            base_url = settings.llm_base_url
            api_key_value = (
                settings.llm_api_key.get_secret_value().strip() or "local-placeholder-key"
            )

        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key_value,
            timeout=settings.llm_timeout_sec,
            max_retries=0,
        )
        # Лимит LimitDeckAI — 4 параллельных текстовых запроса; в конфиге держим запас (3)
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrency)

    def _default_model(self) -> str:
        if self._settings.llm_provider == "ollama":
            return self._settings.ollama_model
        self._settings.get_active_llm_endpoint()
        return self._settings.llm_model

    async def close(self) -> None:
        await self._client.close()

    def _is_retryable(self, exc: Exception) -> bool:
        if isinstance(
            exc,
            (APITimeoutError, APIConnectionError, RateLimitError, asyncio.TimeoutError),
        ):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in self._RETRYABLE_STATUS_CODES
        return False

    def _backoff_delay(self, attempt: int) -> float:
        base = min(0.5 * (2**attempt), 8.0)
        jitter = random.uniform(0.0, 0.25 * base)
        return base + jitter

    def _map_exception(
        self, exc: Exception, *, target_model: str, retryable: bool
    ) -> LLMClientError:
        if isinstance(exc, APIStatusError):
            if exc.status_code == 402:
                return InsufficientBalanceError(
                    f"Недостаточно баланса LimitDeckAI при вызове {target_model} (HTTP 402)."
                )
            if exc.status_code == 409:
                return IdempotencyConflictError(
                    f"Конфликт Idempotency-Key при вызове {target_model} (HTTP 409)."
                )
            return LLMClientError(
                f"Ошибка API ({target_model}): HTTP {exc.status_code}",
                retryable=retryable,
                status_code=exc.status_code,
            )
        return LLMClientError(
            f"Ошибка при обращении к LLM ({target_model}): {type(exc).__name__}",
            retryable=retryable,
        )

    async def check_connection(self) -> list[str]:
        """
        Бесплатная проверка валидности ключа и доступности шлюза через GET /v1/models.
        Не списывает баланс и возвращает список доступных Model ID.
        """
        try:
            async with self._semaphore:
                models_page = await self._client.models.list()
            return [m.id for m in models_page.data if getattr(m, "id", None)]
        except Exception as exc:  # noqa: BLE001
            raise self._map_exception(
                exc,
                target_model="models.list",
                retryable=self._is_retryable(exc),
            ) from exc

    async def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> CompletionResult:
        """
        Non-streaming вызов chat/completions.
        Один и тот же Idempotency-Key передаётся на всех ретраях одного логического запроса,
        защищая баланс от двойного списания при сетевом сбое.
        """
        target_model = model or self._default_model()
        target_max_tokens = max_tokens or self._settings.max_tokens_output
        idem_key = idempotency_key or f"rag-{uuid.uuid4().hex}"
        timed_out_in_flight = False

        for attempt in range(self._settings.llm_max_retries + 1):
            started_at = time.perf_counter()
            try:
                async with self._semaphore:
                    kwargs: dict[str, Any] = {
                        "model": target_model,
                        "messages": list(messages),
                        "temperature": temperature,
                        "max_tokens": target_max_tokens,
                        "extra_headers": {"Idempotency-Key": idem_key},
                    }
                    if response_format is not None:
                        kwargs["response_format"] = response_format

                    response = await self._client.chat.completions.create(**kwargs)

                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                message = response.choices[0].message if response.choices else None
                content = (message.content or "") if message else ""

                usage = response.usage
                prompt_tokens = usage.prompt_tokens if usage else 0
                completion_tokens = usage.completion_tokens if usage else 0
                total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)

                return CompletionResult(
                    content=content,
                    model=target_model,
                    idempotency_key=idem_key,
                    ttft_ms=round(elapsed_ms, 2),
                    total_ms=round(elapsed_ms, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                is_timeout = isinstance(exc, (APITimeoutError, asyncio.TimeoutError))
                if is_timeout:
                    timed_out_in_flight = True

                # If our prior attempt timed out locally, LimitDeckAI may still be finishing
                # the same Idempotency-Key on the server (409 in-flight). Poll gently instead
                # of failing immediately, while real 409 on attempt 0 never retries.
                is_inflight_409 = (
                    timed_out_in_flight
                    and attempt > 0
                    and isinstance(exc, APIStatusError)
                    and exc.status_code == 409
                )
                retryable = self._is_retryable(exc) or is_inflight_409
                if retryable and attempt < self._settings.llm_max_retries:
                    delay = self._backoff_delay(attempt)
                    if is_timeout or is_inflight_409:
                        delay = max(delay, 3.0 * (attempt + 1))
                    await asyncio.sleep(delay)
                    continue
                raise self._map_exception(
                    exc,
                    target_model=target_model,
                    retryable=retryable,
                ) from exc

        raise LLMClientError("Превышено число попыток вызова LLM.", retryable=False)

    async def stream_tokens(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """
        Потоковая генерация ответа (SSE) с фиксацией TTFT и итоговых метрик.
        Для SSE Idempotency-Key не переиспользуется, чтобы не получать HTTP 409.
        """
        target_model = model or self._default_model()
        target_max_tokens = max_tokens or self._settings.max_tokens_output

        for attempt in range(self._settings.llm_max_retries + 1):
            started_at = time.perf_counter()
            first_token_at: float | None = None
            emitted_any_token = False

            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

            try:
                async with self._semaphore:
                    stream = await self._client.chat.completions.create(
                        model=target_model,
                        messages=list(messages),
                        temperature=temperature,
                        max_tokens=target_max_tokens,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                    async for chunk in stream:
                        if getattr(chunk, "usage", None):
                            prompt_tokens = chunk.usage.prompt_tokens
                            completion_tokens = chunk.usage.completion_tokens
                            total_tokens = chunk.usage.total_tokens

                        if not chunk.choices:
                            continue

                        delta = chunk.choices[0].delta
                        token_text = (delta.content or "") if delta else ""
                        if not token_text:
                            continue

                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        emitted_any_token = True

                        yield StreamEvent(kind="delta", text=token_text)

                now = time.perf_counter()
                ttft_ms = round(((first_token_at or now) - started_at) * 1000.0, 2)
                total_ms = round((now - started_at) * 1000.0, 2)

                yield StreamEvent(
                    kind="done",
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens or (prompt_tokens + completion_tokens),
                )
                return
            except Exception as exc:  # noqa: BLE001
                retryable = self._is_retryable(exc) and not emitted_any_token
                if retryable and attempt < self._settings.llm_max_retries:
                    await asyncio.sleep(self._backoff_delay(attempt))
                    continue
                raise self._map_exception(
                    exc,
                    target_model=target_model,
                    retryable=retryable,
                ) from exc


LangChainLLMClient = AsyncLLMClient
