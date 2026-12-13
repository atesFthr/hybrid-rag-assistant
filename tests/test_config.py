"""Tests for application configuration and schemas."""

from pathlib import Path

import pytest
from pydantic import SecretStr
from src.config import Settings
from src.schemas import ChatMessage, QueryRequest


def test_settings_mask_api_key_in_repr(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("ldai_secret_test_value"),
        llm_model="test-model",
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "registry.json",
    )
    assert "ldai_secret_test_value" not in repr(settings)
    assert "ldai_secret_test_value" not in str(settings)


def test_settings_validate_placeholder_key(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="limitdeck",
        llm_api_key=SecretStr("ldai_replace_with_your_key"),
        llm_model="some-model",
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "registry.json",
    )
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        settings.get_active_llm_endpoint()


def test_settings_ollama_endpoint(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        ollama_model="qwen2.5:3b",
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "registry.json",
    )
    base_url, api_key, model = settings.get_active_llm_endpoint()
    assert "11434" in base_url
    assert api_key == "ollama"
    assert model == "qwen2.5:3b"


def test_query_request_history_length_guard() -> None:
    req = QueryRequest(question="Какие лимиты RPM у API?")
    assert req.only_active is True

    long_history = [
        ChatMessage(role="user", content="x" * 2000),
        ChatMessage(role="assistant", content="y" * 2000),
        ChatMessage(role="user", content="z" * 2000),
        ChatMessage(role="assistant", content="w" * 2000),
        ChatMessage(role="user", content="q" * 500),
    ]
    with pytest.raises(ValueError, match="8000"):
        QueryRequest(question="Уточнение", history=long_history)
