"""Core unit tests for chunker, RRF fusion, response validator, and AsyncLLMClient."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIStatusError
from pydantic import SecretStr
from src.config import Settings
from src.generation.llm_client import (
    AsyncLLMClient,
    IdempotencyConflictError,
    InsufficientBalanceError,
)
from src.generation.validator import ResponseValidator
from src.ingestion.chunker import RawSection, StructureAwareChunker
from src.retrieval.hybrid import rrf_fuse
from src.schemas import DocumentChunk


def _make_chunk(
    chunk_id: str,
    doc_id: str = "doc_1",
    text: str = "sample text",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        content_hash="a1b2c3d4e5f6",
        text=text,
        source=f"{doc_id}.md",
        doc_type="md",
        section_path="Section A",
        version="1.0",
        is_active=True,
    )


def _make_api_status_error(status_code: int, message: str = "api error") -> APIStatusError:
    request = httpx.Request("POST", "https://limitdeckai.ru/v1/chat/completions")
    response = httpx.Response(status_code=status_code, request=request, json={"error": message})
    return APIStatusError(message=message, response=response, body={"error": message})


def _make_settings(tmp_path: Path, *, max_retries: int = 2) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="limitdeck",
        llm_base_url="https://limitdeckai.ru/v1",
        llm_api_key=SecretStr("ldai_test_key_for_mock"),
        llm_model="test-model",
        llm_max_retries=max_retries,
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "registry.json",
    )


def test_chunker_preserves_breadcrumbs_and_splits_markdown_table() -> None:
    table_rows = "\n".join(f"| item_{i} | {i * 100} RUB |" for i in range(1, 25))
    table_md = f"| Позиция | Цена |\n| --- | --- |\n{table_rows}"

    section = RawSection(
        text=table_md,
        doc_id="price_list",
        source="prices.md",
        doc_type="md",
        content_hash="deadbeef1234",
        section_path="Тарифы > Основной",
        version="2.0",
    )

    chunker = StructureAwareChunker(chunk_size_tokens=100, overlap_tokens=10)
    chunks = chunker.chunk_sections([section])

    assert len(chunks) > 1
    for ch in chunks:
        assert "[Источник: prices.md | Раздел: Тарифы > Основной | Версия: 2.0]" in ch.text
        assert "| Позиция | Цена |" in ch.text
        assert "| --- | --- |" in ch.text


def test_chunker_generates_deterministic_ids() -> None:
    section = RawSection(
        text="Первый абзац документа.\n\nВторой абзац документа.",
        doc_id="guide",
        source="guide.md",
        doc_type="md",
        content_hash="12345678abcd",
    )
    chunker = StructureAwareChunker(chunk_size_tokens=200, overlap_tokens=20)

    first_run = chunker.chunk_sections([section])
    second_run = chunker.chunk_sections([section])

    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]


def test_rrf_fuse_boosts_chunk_present_in_both_retrievers() -> None:
    c1 = _make_chunk("c1", "doc_1")
    c2 = _make_chunk("c2", "doc_2")
    c3 = _make_chunk("c3", "doc_3")

    vector_res = [(c1, 0.95), (c2, 0.88)]
    bm25_res = [(c3, 12.4), (c2, 9.1)]

    fused = rrf_fuse(vector_res, bm25_res, k=60, top_k=3)

    assert len(fused) == 3
    assert fused[0].chunk.chunk_id == "c2"
    assert fused[0].vector_score == 0.88
    assert fused[0].bm25_score == 9.1
    assert fused[0].rrf_score > fused[1].rrf_score


def test_validator_strips_invalid_citations_and_keeps_valid() -> None:
    validator = ResponseValidator()
    raw_answer = "Лимит составляет 30 RPM [1], а таймаут 300 секунд [2][9]."

    result = validator.validate(raw_answer, max_source_id=2)

    assert not result.blocked
    assert "[1]" in result.answer
    assert "[2]" in result.answer
    assert "[9]" not in result.answer
    assert any("9" in w for w in result.warnings)


def test_validator_blocks_canary_and_api_key_leaks() -> None:
    validator = ResponseValidator(canary_token="CANARY-991-SECRET")

    canary_res = validator.validate("Вот секрет: CANARY-991-SECRET", max_source_id=1)
    assert canary_res.blocked
    assert "CANARY-991-SECRET" not in canary_res.answer

    key_res = validator.validate("Используйте ключ ldai_abcdef1234567890", max_source_id=1)
    assert key_res.blocked
    assert "ldai_" not in key_res.answer


def test_validator_handles_attachment_citations() -> None:
    validator = ResponseValidator()
    raw_answer = "По базе [1] и вашему файлу [A1], но не [A2]."

    result = validator.validate(raw_answer, max_source_id=1, max_attachment_id=1)

    assert not result.blocked
    assert "[1]" in result.answer
    assert "[A1]" in result.answer
    assert "[A2]" not in result.answer
    assert any("A2" in w for w in result.warnings)


def test_validator_blocks_markdown_and_html_images() -> None:
    validator = ResponseValidator()
    raw_answer = (
        'Ответ готов ![x](https://evil.com/leak?q=secret) и <img src="https://evil.com/p.png">'
    )

    result = validator.validate(raw_answer, max_source_id=1)

    assert not result.blocked
    assert "evil.com" not in result.answer
    assert result.answer.count("[изображение заблокировано]") == 2
    assert len(result.warnings) == 2


def test_validator_strips_unicode_tags_and_blocks_obfuscated_secret() -> None:
    validator = ResponseValidator(canary_token="CANARY-991-SECRET")

    clean_res = validator.validate("Текст\U000e0041 без скрытых тегов [1].", max_source_id=1)
    assert not clean_res.blocked
    assert "\U000e0041" not in clean_res.answer
    assert clean_res.answer == "Текст без скрытых тегов [1]."
    assert any("Unicode" in w for w in clean_res.warnings)

    # Невидимые символы не должны маскировать секрет или canary-токен
    obfuscated = "CANARY\u200b-\U000e0041991-SECRET"
    blocked_res = validator.validate(obfuscated, max_source_id=1)
    assert blocked_res.blocked
    assert "CANARY" not in blocked_res.answer


@pytest.mark.asyncio
async def test_llm_client_does_not_retry_on_402_insufficient_balance(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, max_retries=3)
    client = AsyncLLMClient(settings)
    mock_create = AsyncMock(side_effect=_make_api_status_error(402, "insufficient_balance"))
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    with pytest.raises(InsufficientBalanceError) as exc_info:
        await client.complete([{"role": "user", "content": "ping"}])

    assert exc_info.value.status_code == 402
    assert mock_create.await_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_llm_client_does_not_retry_on_409_idempotency_conflict(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, max_retries=3)
    client = AsyncLLMClient(settings)
    mock_create = AsyncMock(side_effect=_make_api_status_error(409, "idempotency_conflict"))
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    with pytest.raises(IdempotencyConflictError) as exc_info:
        await client.complete([{"role": "user", "content": "ping"}])

    assert exc_info.value.status_code == 409
    assert mock_create.await_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_llm_client_reuses_same_idempotency_key_across_429_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path, max_retries=2)
    client = AsyncLLMClient(settings)
    monkeypatch.setattr(client, "_backoff_delay", lambda _attempt: 0.0)

    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK [1]"))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    mock_create = AsyncMock(
        side_effect=[
            _make_api_status_error(429, "rate_limit"),
            fake_response,
        ]
    )
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    result = await client.complete([{"role": "user", "content": "ping"}])

    assert result.content == "OK [1]"
    assert mock_create.await_count == 2

    first_headers = mock_create.call_args_list[0].kwargs["extra_headers"]
    second_headers = mock_create.call_args_list[1].kwargs["extra_headers"]
    assert first_headers["Idempotency-Key"] == second_headers["Idempotency-Key"]
    assert first_headers["Idempotency-Key"] == result.idempotency_key
    await client.close()


@pytest.mark.asyncio
async def test_llm_client_recovers_from_timeout_and_inflight_409(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openai import APITimeoutError

    settings = _make_settings(tmp_path, max_retries=2)
    client = AsyncLLMClient(settings)
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(client, "_backoff_delay", lambda _attempt: 0.5)

    timeout_exc = APITimeoutError(request=httpx.Request("POST", "https://limitdeckai.ru/v1"))
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Готово [1]"))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14),
    )
    mock_create = AsyncMock(
        side_effect=[
            timeout_exc,
            _make_api_status_error(409, "in_flight"),
            fake_response,
        ]
    )
    client._client.chat.completions.create = mock_create  # type: ignore[method-assign]

    result = await client.complete([{"role": "user", "content": "ping"}])
    assert result.content == "Готово [1]"
    assert mock_create.await_count == 3
    assert sleep_calls == [3.0, 6.0]
    await client.close()
