"""Application configuration and secret management."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, BeforeValidator, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_provider(value: object) -> str:
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"cloud", "limitdeck"}:
            return "limitdeck"
        if low in {"local", "ollama"}:
            return "ollama"
    return str(value)


ProviderType = Annotated[Literal["limitdeck", "ollama"], BeforeValidator(_normalize_provider)]


class Settings(BaseSettings):
    """Centralized settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM provider & credentials (kept strictly on backend)
    llm_provider: ProviderType = Field(
        default="limitdeck",
        validation_alias=AliasChoices("LLM_PROVIDER_MODE", "LLM_PROVIDER"),
    )
    llm_base_url: str = "https://limitdeckai.ru/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    rewrite_model: str = ""

    # Optional local Ollama fallback
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:3b"

    # Generation & API rate limits
    max_tokens_output: int = Field(default=1500, ge=64, le=32768)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    llm_timeout_sec: float = Field(
        default=90.0,
        ge=5.0,
        le=300.0,
        validation_alias=AliasChoices("LLM_TIMEOUT_SEC", "LLM_TIMEOUT_SECONDS"),
    )
    llm_connect_timeout_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    llm_max_concurrency: int = Field(default=3, ge=1, le=4)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Local CPU retrieval models
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"

    # Chunking & retrieval parameters
    chunk_size: int = Field(default=1200, ge=200, le=4000)
    chunk_overlap: int = Field(default=180, ge=0, le=1000)
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    rerank_min_score: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("RERANK_MIN_SCORE", "RERANK_THRESHOLD"),
    )

    # Local storage paths
    qdrant_path: Path = Path("./data/storage/qdrant")
    qdrant_collection: str = "knowledge_base"
    bm25_path: Path = Field(
        default=Path("./data/storage/bm25_index.pkl"),
        validation_alias=AliasChoices("BM25_PATH", "BM25_INDEX_PATH"),
    )
    registry_path: Path = Field(
        default=Path("./data/storage/doc_registry.json"),
        validation_alias=AliasChoices("REGISTRY_PATH", "INGEST_REGISTRY_PATH"),
    )
    refunds_path: Path = Path("./data/storage/refund_requests.jsonl")
    log_file_path: Path = Path("./data/logs/app.jsonl")

    # Backend API guardrails
    max_upload_mb: int = Field(default=20, ge=1, le=100)
    max_url_download_mb: int = Field(default=10, ge=1, le=50)
    rate_limit_per_minute: int = Field(default=30, ge=1, le=120)
    canary_token: str = ""

    # Frontend -> Backend URL
    backend_url: str = "http://localhost:8000"

    # Optional Langfuse observability (auto-enabled when keys are set, disabled if empty or false)
    langfuse_enabled: bool | None = None
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST"),
    )

    def is_langfuse_active(self) -> bool:
        """Return True when Langfuse tracing is enabled and both API keys are configured."""
        if self.langfuse_enabled is False:
            return False
        return bool(
            self.langfuse_public_key.strip() and self.langfuse_secret_key.get_secret_value().strip()
        )

    @model_validator(mode="after")
    def ensure_writable_storage(self) -> "Settings":
        """Fail-fast check that storage directories exist and are writable."""
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.refunds_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        for folder in (
            self.qdrant_path,
            self.bm25_path.parent,
            self.registry_path.parent,
            self.refunds_path.parent,
            self.log_file_path.parent,
        ):
            probe = folder / ".write_probe"
            try:
                probe.write_text("ok", encoding="utf-8")
                probe.unlink(missing_ok=True)
            except OSError as exc:
                raise ValueError(f"Директория хранилища недоступна для записи: {folder}") from exc
        return self

    def get_active_llm_endpoint(self, model_override: str | None = None) -> tuple[str, str, str]:
        """Return (base_url, api_key, model_id) for the active LLM provider."""
        if self.llm_provider == "ollama":
            model_id = model_override or self.ollama_model
            if not model_id:
                raise ValueError("OLLAMA_MODEL не задан.")
            return self.ollama_base_url, "ollama", model_id

        api_key = self.llm_api_key.get_secret_value().strip()
        if not api_key or api_key in {
            "ldai_replace_with_your_key",
            "ldai_your_secret_key_here",
        }:
            raise ValueError(
                "LLM_API_KEY не задан или содержит шаблонное значение. "
                "Укажите реальный ключ в файле .env."
            )
        model_id = (model_override or self.llm_model).strip()
        if not model_id or model_id == "replace-with-model-id-from-catalog":
            raise ValueError("LLM_MODEL не задан в .env.")
        if not self.llm_base_url.strip():
            raise ValueError("LLM_BASE_URL не задан в .env.")
        return self.llm_base_url, api_key, model_id


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
