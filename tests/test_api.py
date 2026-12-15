"""API integration tests covering RBAC, refunds (HITL + idempotency), logging, and RAG."""

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionMessageParam
from pydantic import SecretStr
from src.api.main import create_app
from src.config import Settings
from src.container import build_services
from src.generation.llm_client import (
    CompletionResult,
    IdempotencyConflictError,
    InsufficientBalanceError,
    StreamEvent,
)


class ApiDummyEmbedder:
    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.2, 0.4, 0.6, 0.8] for _ in texts]

    def encode_query(self, query: str) -> list[float]:
        return [0.2, 0.4, 0.6, 0.8]


class ApiDummyReranker:
    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        return [0.92 for _ in texts]


class ApiDummyLLM:
    def __init__(self, error_mode: str | None = None) -> None:
        self.error_mode = error_mode

    async def check_connection(self) -> list[str]:
        return ["test-model", "backup-model"]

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
        if self.error_mode == "402":
            raise InsufficientBalanceError()
        if self.error_mode == "409":
            raise IdempotencyConflictError()
        return CompletionResult(
            content="Лимит составляет 30 RPM [1].",
            model="test-model",
            idempotency_key=idempotency_key or "rag-test",
            ttft_ms=20.0,
            total_ms=25.0,
            prompt_tokens=90,
            completion_tokens=12,
            total_tokens=102,
        )

    async def stream_tokens(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(kind="delta", text="Лимит ")
        yield StreamEvent(kind="delta", text="30 RPM [1].")
        yield StreamEvent(
            kind="done",
            prompt_tokens=90,
            completion_tokens=12,
            total_tokens=102,
            ttft_ms=10.0,
            total_ms=25.0,
        )


def _create_test_client(
    tmp_path: Path,
    error_mode: str | None = None,
    max_upload_mb: int = 20,
) -> tuple[TestClient, Path]:
    log_path = tmp_path / "logs" / "app.jsonl"
    settings = Settings(
        _env_file=None,
        llm_provider="limitdeck",
        llm_api_key=SecretStr("ldai_super_secret_should_never_leak"),
        llm_model="test-model",
        rerank_min_score=0.2,
        max_upload_mb=max_upload_mb,
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "reg.json",
        refunds_path=tmp_path / "refunds.jsonl",
        log_file_path=log_path,
    )
    services = build_services(
        settings=settings,
        embedder=ApiDummyEmbedder(),
        reranker=ApiDummyReranker(),
        llm_client=ApiDummyLLM(error_mode=error_mode),
        in_memory_qdrant=True,
    )
    app = create_app(services_override=services)
    return TestClient(app), log_path


def test_health_llm_check_and_stats_hide_secret_key(tmp_path: Path) -> None:
    client, _ = _create_test_client(tmp_path)
    health_resp = client.get("/health?check_llm=true")
    assert health_resp.status_code == 200
    h_body = health_resp.json()
    assert h_body["status"] == "ok"
    assert h_body["llm_gateway_reachable"] is True
    assert "X-Trace-ID" in health_resp.headers

    check_resp = client.get("/llm/check")
    assert check_resp.status_code == 200
    assert check_resp.json()["model_available"] is True

    stats_resp = client.get("/stats")
    assert stats_resp.status_code == 200
    assert "ldai_super_secret" not in stats_resp.text
    assert stats_resp.json()["llm_model_configured"] is True
    assert stats_resp.json()["llm_model"] == "test-model"


def test_rbac_roles_and_refund_ticket_workflow(tmp_path: Path) -> None:
    client, log_path = _create_test_client(tmp_path)

    # 1. Capabilities endpoint
    assert client.get("/auth/me", headers={"X-User-Role": "admin"}).json()["can_ingest"] is True
    seller_caps = client.get("/auth/me", headers={"X-User-Role": "seller"}).json()
    assert seller_caps["can_ingest"] is False
    assert seller_caps["can_create_refunds"] is True
    buyer_caps = client.get("/auth/me", headers={"X-User-Role": "buyer"}).json()
    assert buyer_caps["can_ingest"] is False
    assert buyer_caps["can_create_refunds"] is False
    assert client.get("/auth/me", headers={"X-User-Role": "hacker"}).status_code == 403

    # 2. Only admin may ingest documents
    md_files = {"file": ("notes.md", "# API\nЛимит 30 RPM.".encode())}
    assert client.post("/ingest/file", files=md_files).status_code == 403  # default buyer
    assert (
        client.post(
            "/ingest/file",
            files=md_files,
            headers={"X-User-Role": "seller"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/ingest/file",
            files=md_files,
            headers={"X-User-Role": "admin"},
        ).status_code
        == 200
    )

    # 3. Refunds: buyer blocked (403), seller allowed with idempotency + HITL threshold
    refund_payload = {
        "order_id": "ORD-101",
        "customer_email": "buyer@example.com",
        "tariff": "Премиум",
        "amount_rub": 25000.0,
        "days_since_purchase": 10,
        "reason": "Дубль списания",
        "idempotency_key": "idem-ord-101",
    }
    assert (
        client.post(
            "/returns",
            json=refund_payload,
            headers={"X-User-Role": "buyer"},
        ).status_code
        == 403
    )
    r_ok = client.post("/returns", json=refund_payload, headers={"X-User-Role": "seller"})
    assert r_ok.status_code == 200
    t1 = r_ok.json()["ticket"]
    assert t1["status"] == "approved_auto"
    assert t1["operation_code"] == "REF-PREM-2026"
    assert r_ok.json()["idempotent_replay"] is False

    # Replay with same idempotency_key returns existing ticket
    r_dup = client.post("/returns", json=refund_payload, headers={"X-User-Role": "seller"})
    assert r_dup.status_code == 200
    assert r_dup.json()["idempotent_replay"] is True
    assert r_dup.json()["ticket"]["ticket_id"] == t1["ticket_id"]

    # High amount > 100 000 RUB triggers HITL
    hitl_payload = {**refund_payload, "amount_rub": 150000.0, "idempotency_key": "idem-ord-102"}
    r_hitl = client.post("/returns", json=hitl_payload, headers={"X-User-Role": "seller"})
    assert r_hitl.status_code == 200
    assert r_hitl.json()["ticket"]["status"] == "pending_hitl_approval"
    assert r_hitl.json()["ticket"]["requires_hitl"] is True

    # 4. All 3 roles can query RAG, only admin can read /logs/recent
    assert (
        client.post(
            "/query",
            json={"question": "Какой лимит RPM?"},
            headers={"X-User-Role": "buyer"},
        ).status_code
        == 200
    )
    assert client.get("/logs/recent", headers={"X-User-Role": "seller"}).status_code == 403
    logs_resp = client.get("/logs/recent", headers={"X-User-Role": "admin"})
    assert logs_resp.status_code == 200
    assert len(logs_resp.json()["entries"]) >= 3

    # 5. Persistent JSONL log file exists and stores valid JSON lines
    assert log_path.exists()
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert any(entry["stage"] == "rbac_denied" for entry in lines)
    assert any(entry["stage"] == "refund_create" for entry in lines)


def test_ingest_query_stream_413_402_and_409_mapping(tmp_path: Path) -> None:
    client, _ = _create_test_client(tmp_path, max_upload_mb=1)
    admin_hdr = {"X-User-Role": "admin"}

    bad = client.post("/ingest/file", files={"file": ("malware.exe", b"MZ...")}, headers=admin_hdr)
    assert bad.status_code == 400
    assert "trace_id" in bad.json()

    oversized = client.post(
        "/ingest/file",
        files={"file": ("huge.md", b"a" * (1024 * 1024 + 10))},
        headers=admin_hdr,
    )
    assert oversized.status_code == 413

    good = client.post(
        "/ingest/file",
        files={"file": ("notes.md", "# API\nЛимит 30 RPM.".encode())},
        headers=admin_hdr,
    )
    assert good.status_code == 200
    assert good.json()["status"] == "indexed"

    q = client.post("/query", json={"question": "Какой лимит RPM?"})
    assert q.status_code == 200
    body = q.json()
    assert body["refused"] is False
    assert body["trace_id"]
    assert body["metrics"]["prompt_tokens"] == 90
    assert "[1]" in body["answer"]

    stream_resp = client.post("/query/stream", json={"question": "Какой лимит RPM?"})
    assert stream_resp.status_code == 200
    assert stream_resp.headers.get("X-Accel-Buffering") == "no"
    assert "event: metadata" in stream_resp.text
    assert "event: token" in stream_resp.text
    assert "event: done" in stream_resp.text

    # Verify HTTP 402 and 409 global handlers
    client_402, _ = _create_test_client(tmp_path / "b402", error_mode="402")
    client_402.post(
        "/ingest/file",
        files={"file": ("notes.md", "# API\nЛимит 30 RPM.".encode())},
        headers=admin_hdr,
    )
    r402 = client_402.post("/query", json={"question": "Какой лимит RPM?"})
    assert r402.status_code == 402
    assert r402.json()["error"] == "insufficient_balance"

    client_409, _ = _create_test_client(tmp_path / "b409", error_mode="409")
    client_409.post(
        "/ingest/file",
        files={"file": ("notes.md", "# API\nЛимит 30 RPM.".encode())},
        headers=admin_hdr,
    )
    r409 = client_409.post("/query", json={"question": "Какой лимит RPM?"})
    assert r409.status_code == 409
    assert r409.json()["error"] == "idempotency_conflict"


def test_query_logs_rewrite_prompt_dynamic_prompt_and_used_chunks(tmp_path: Path) -> None:
    client, _ = _create_test_client(tmp_path)
    admin_hdr = {"X-User-Role": "admin"}

    ingest_res = client.post(
        "/ingest/file",
        files={"file": ("notes.md", "# API\nЛимит 30 RPM.".encode())},
        headers=admin_hdr,
    )
    assert ingest_res.status_code == 200

    stream_resp = client.post(
        "/query/stream",
        json={
            "question": "А какой там лимит?",
            "history": [{"role": "user", "content": "Расскажи про API"}],
        },
        headers={"X-Trace-ID": "trace-debug-001", "X-User-Role": "buyer"},
    )
    assert stream_resp.status_code == 200

    logs_resp = client.get("/logs/recent?limit=20", headers=admin_hdr)
    assert logs_resp.status_code == 200
    entries = [e for e in logs_resp.json()["entries"] if e.get("trace_id") == "trace-debug-001"]
    by_stage = {e["stage"]: e for e in entries}

    assert "rewrite_query" in by_stage
    assert "Расскажи про API" in by_stage["rewrite_query"]["rewrite_input_prompt"]
    assert "А какой там лимит?" in by_stage["rewrite_query"]["rewrite_input_prompt"]
    assert by_stage["rewrite_query"]["original_question"] == "А какой там лимит?"
    assert by_stage["rewrite_query"]["rewritten_query"]

    assert "retrieve" in by_stage
    cand = by_stage["retrieve"]["candidates"][0]
    assert cand["rank"] == 1
    assert cand["doc_id"] == "notes"
    assert cand["chunk_id"]
    assert "section_path" in cand

    assert "llm_prompt" in by_stage
    assert "<sources>" in by_stage["llm_prompt"]["dynamic_prompt"]
    assert (
        "<user_question>А какой там лимит?</user_question>"
        in by_stage["llm_prompt"]["dynamic_prompt"]
    )

    assert "stream_complete" in by_stage
    assert by_stage["stream_complete"]["used_citations"] == [1]
    assert by_stage["stream_complete"]["used_chunks"][0]["doc_id"] == "notes"


def test_langfuse_tracer_noop_masking_and_feedback_endpoint(tmp_path: Path) -> None:
    from src.langfuse_tracer import LangfuseTracer, _mask_payload

    # 1. Secret masking on payloads before leaving backend
    masked = _mask_payload({"prompt": "key=ldai_secret123456", "nested": ["sk-test1234567890abcd"]})
    assert masked["prompt"] == "key=[REDACTED_KEY]"
    assert masked["nested"][0] == "[REDACTED_KEY]"

    # 2. Disabled tracer behaves as clean No-Op
    client, _ = _create_test_client(tmp_path)
    stats = client.get("/stats").json()
    assert stats["langfuse_enabled"] is False

    fb_disabled = client.post(
        "/feedback",
        json={"trace_id": "trace-fb-01", "score": 1, "comment": "Точно"},
        headers={"X-User-Role": "buyer"},
    )
    assert fb_disabled.status_code == 200
    assert fb_disabled.json() == {"ok": True, "trace_id": "trace-fb-01", "langfuse_synced": False}

    # 3. Fake Langfuse client captures observations, TTFT, finish, and feedback score
    recorded_obs: list[dict[str, Any]] = []
    recorded_scores: list[dict[str, Any]] = []

    class FakeSpan:
        def __init__(self, name: str, as_type: str, **kwargs: Any) -> None:
            self.data = {"name": name, "as_type": as_type, **kwargs, "ended": False}
            recorded_obs.append(self.data)

        def start_observation(self, *, name: str, as_type: str = "span", **kwargs: Any) -> Any:
            return FakeSpan(name, as_type, **kwargs)

        def update(self, **kwargs: Any) -> None:
            self.data.update(kwargs)

        def score_trace(self, **kwargs: Any) -> None:
            recorded_scores.append(kwargs)

        def end(self) -> None:
            self.data["ended"] = True

    class FakeLangfuseClient:
        def auth_check(self) -> bool:
            return True

        def start_observation(self, *, name: str, as_type: str = "span", **kwargs: Any) -> FakeSpan:
            return FakeSpan(name, as_type, **kwargs)

        def create_score(self, **kwargs: Any) -> None:
            recorded_scores.append(kwargs)

        def flush(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    cfg = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "lf_q",
        bm25_path=tmp_path / "lf_bm25.pkl",
        registry_path=tmp_path / "lf_reg.json",
        refunds_path=tmp_path / "lf_ref.jsonl",
        log_file_path=tmp_path / "lf_app.jsonl",
    )
    tracer = LangfuseTracer(cfg, client_override=FakeLangfuseClient())
    assert tracer.check_auth() is True

    session = tracer.start_trace(app_trace_id="trace-lf-1", question="Лимит?", role="buyer")
    session.record_retrieval(
        query="Лимит?",
        candidates=[{"rank": 1, "doc_id": "notes", "rerank_score": 0.9}],
        passed_confidence_gate=True,
        rerank_min_score=0.2,
    )
    session.start_generation(
        model="test-model",
        system_prompt="SYS",
        dynamic_prompt="DYN",
        temperature=0.1,
        max_tokens=500,
    )
    session.mark_first_token()
    session.finish_generation(output_text="Ответ [1]", prompt_tokens=10, completion_tokens=5)
    session.finish(answer="Ответ [1]", refused=False, used_citations=[1])
    assert tracer.record_user_feedback(app_trace_id="trace-lf-1", score=1) is True

    names = [o["name"] for o in recorded_obs]
    assert names == ["rag_query", "hybrid_retrieve", "confidence_gate", "rag_generate"]
    assert all(o["ended"] for o in recorded_obs)
    assert "completion_start_time" in recorded_obs[-1]
    assert any(s["name"] == "user_feedback" and s["value"] == 1.0 for s in recorded_scores)


def test_langfuse_session_id_and_user_id_propagation(tmp_path: Path) -> None:
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from src.langfuse_tracer import LangfuseTracer

    class _NoopSpanExporter:
        def export(self, _spans: Any) -> SpanExportResult:
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_lf = Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        tracer_provider=provider,
        span_exporter=_NoopSpanExporter(),  # type: ignore[arg-type]
    )

    cfg = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "s_q",
        bm25_path=tmp_path / "s_bm25.pkl",
        registry_path=tmp_path / "s_reg.json",
        refunds_path=tmp_path / "s_ref.jsonl",
        log_file_path=tmp_path / "s_app.jsonl",
    )
    tracer = LangfuseTracer(cfg, client_override=otel_lf)
    sess = tracer.start_trace(
        app_trace_id="trace-sess-1",
        question="Какие лимиты?",
        role="buyer",
        endpoint="/query/stream",
        session_id="chat-sess-99",
        user_id="buyer:ui-client-1",
    )
    sess.record_retrieval(
        query="Какие лимиты?",
        candidates=[{"rank": 1, "doc_id": "notes", "rerank_score": 0.9}],
        passed_confidence_gate=True,
        rerank_min_score=0.2,
    )
    sess.start_generation(
        model="test-model",
        system_prompt="SYS",
        dynamic_prompt="DYN",
        temperature=0.1,
        max_tokens=200,
    )
    sess.mark_first_token()
    sess.finish_generation(output_text="Лимит 30 RPM [1]", prompt_tokens=12, completion_tokens=6)
    sess.finish(answer="Лимит 30 RPM [1]", refused=False, used_citations=[1])

    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    for sp in spans:
        attrs = dict(sp.attributes or {})
        assert attrs.get("session.id") == "chat-sess-99"
        assert attrs.get("user.id") == "buyer:ui-client-1"
        assert attrs.get("langfuse.trace.tags") == ("role:buyer",)

    # Verify API /query/stream + /feedback log session_id
    client, log_path = _create_test_client(tmp_path / "api")
    resp = client.post(
        "/query/stream",
        json={"question": "Лимит RPM?", "session_id": "chat-api-42"},
        headers={"X-User-Role": "seller", "X-Trace-ID": "tr-sess-42"},
    )
    assert resp.status_code == 200
    fb = client.post(
        "/feedback",
        json={"trace_id": "tr-sess-42", "score": 1, "session_id": "chat-api-42"},
        headers={"X-User-Role": "seller"},
    )
    assert fb.status_code == 200
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert any(
        e.get("stage") == "stream_start" and e.get("session_id") == "chat-api-42" for e in lines
    )
    assert any(
        e.get("stage") == "user_feedback" and e.get("session_id") == "chat-api-42" for e in lines
    )
