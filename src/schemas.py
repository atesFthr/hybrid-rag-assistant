"""Pydantic data contracts shared across ingestion, retrieval, generation, and API."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

DocType = Literal["pdf", "md", "url", "txt"]
UserRole = Literal["admin", "seller", "buyer"]
TariffType = Literal["Базовый", "Премиум", "Корпоративный"]


class DocumentChunk(BaseModel):
    """Single indexed chunk with canonical doc_id, content_hash, and hierarchy metadata."""

    chunk_id: str
    doc_id: str
    content_hash: str
    text: str
    source: str
    doc_type: DocType
    page: int | None = None
    section_path: str = ""
    version: str = "1.0"
    is_active: bool = True


class RetrievedChunk(BaseModel):
    """Chunk enriched with scores from each retrieval stage."""

    chunk: DocumentChunk
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class ChatMessage(BaseModel):
    """Single turn in conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2500)


ChatTurn = ChatMessage


class QueryRequest(BaseModel):
    """Incoming user query payload for RAG pipeline."""

    question: str = Field(min_length=2, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=6)
    only_active: bool = True
    top_n: int = Field(default=5, ge=1, le=10)
    session_id: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_total_history_length(self) -> "QueryRequest":
        total_chars = sum(len(turn.content) for turn in self.history)
        if total_chars > 8000:
            raise ValueError(
                "Суммарная длина истории диалога превышает допустимый лимит (8000 симв.)."
            )
        return self


class Citation(BaseModel):
    """Source citation shown alongside the generated answer."""

    index: int
    doc_id: str
    source: str
    doc_type: DocType
    page: int | None = None
    section_path: str = ""
    version: str = "1.0"
    snippet: str
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float
    rerank_score: float


class LatencyAndTokenMetrics(BaseModel):
    """Execution timing and token consumption metrics."""

    ttft_ms: int | None = None
    total_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    """Final structured RAG response returned by the backend API."""

    trace_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    rewritten_query: str | None = None
    validation_warnings: list[str] = Field(default_factory=list)
    metrics: LatencyAndTokenMetrics = Field(default_factory=LatencyAndTokenMetrics)


class IngestResponse(BaseModel):
    """Result of incremental upsert into the knowledge base."""

    source: str
    doc_id: str
    content_hash: str
    status: Literal["indexed", "updated", "unchanged"]
    chunks_added: int = 0
    message: str = ""


class StatsResponse(BaseModel):
    """Non-sensitive knowledge base and active model status."""

    documents_count: int
    active_documents_count: int
    chunks_count: int
    llm_provider: str
    llm_model: str
    llm_model_configured: bool
    embedding_model: str
    reranker_model: str
    langfuse_enabled: bool = False


class FeedbackRequest(BaseModel):
    """User satisfaction score linked to a specific RAG trace_id."""

    trace_id: str = Field(min_length=4, max_length=64)
    score: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=500)
    session_id: str | None = Field(default=None, min_length=1, max_length=200)


class FeedbackResponse(BaseModel):
    """Acknowledgement for persisted user feedback."""

    ok: bool
    trace_id: str
    langfuse_synced: bool


class RoleInfoResponse(BaseModel):
    """Active session role and backend-enforced permissions."""

    role: UserRole
    can_ingest: bool
    can_create_refunds: bool
    can_query: bool
    can_view_logs: bool


class RefundRequestCreate(BaseModel):
    """Deterministic JSON-schema validated payload for creating a refund request."""

    order_id: str = Field(min_length=2, max_length=64)
    customer_email: str = Field(min_length=3, max_length=120)
    tariff: TariffType = "Базовый"
    amount_rub: float = Field(gt=0, le=10_000_000)
    days_since_purchase: int = Field(ge=0, le=365)
    reason: str = Field(min_length=5, max_length=1000)
    idempotency_key: str | None = Field(default=None, min_length=6, max_length=128)


class RefundTicket(BaseModel):
    """Persisted refund ticket evaluated against policy_refund_v2 rules."""

    ticket_id: str
    created_at: str
    created_by_role: UserRole
    order_id: str
    customer_email: str
    tariff: TariffType
    amount_rub: float
    days_since_purchase: int
    reason: str
    operation_code: str
    status: Literal["approved_auto", "pending_hitl_approval", "outside_window_review"]
    requires_hitl: bool
    policy_note: str
    idempotency_key: str
