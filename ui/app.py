"""Thin Streamlit Web UI with role switching (admin / seller / buyer) over FastAPI."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
HTTP_TIMEOUT_SEC = float(os.getenv("UI_HTTP_TIMEOUT_SEC", "60.0"))
STREAM_TIMEOUT_SEC = float(os.getenv("UI_STREAM_TIMEOUT_SEC", "180.0"))
MAX_HISTORY_TURNS = 6

ROLE_LABELS: dict[str, str] = {
    "admin": "Админ",
    "seller": "Продавец",
    "buyer": "Покупатель",
}

ROLE_DESCRIPTIONS: dict[str, str] = {
    "admin": "Добавление и нарезка документов в чанки, чат по базе знаний, заявки и просмотр логов.",
    "seller": "Оформление заявок на возврат (с HITL-проверкой суммы/срока) и чат по базе знаний.",
    "buyer": "Только вопросы по теме чанков базы знаний (read-only).",
}


def _init_session_state() -> None:
    if "client_id" not in st.session_state:
        st.session_state.client_id = f"ui-{uuid.uuid4().hex[:12]}"
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"chat-{uuid.uuid4().hex[:12]}"
    if "user_role" not in st.session_state:
        st.session_state.user_role = "buyer"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "only_active" not in st.session_state:
        st.session_state.only_active = True
    if "top_n" not in st.session_state:
        st.session_state.top_n = 5
    if "feedback_sent" not in st.session_state:
        st.session_state.feedback_sent = {}


def _base_headers() -> dict[str, str]:
    return {
        "X-Client-ID": st.session_state.client_id,
        "X-Session-ID": st.session_state.session_id,
        "X-User-Role": st.session_state.user_role,
        "X-Trace-ID": uuid.uuid4().hex[:12],
    }


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            return str(body.get("detail") or body.get("error") or resp.text)
    except ValueError:
        pass
    return resp.text or "Неизвестная ошибка"


def fetch_auth_me() -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{BACKEND_URL}/auth/me", headers=_base_headers())
            if resp.is_success:
                return resp.json()
    except httpx.RequestError:
        return None
    return None


def fetch_stats() -> tuple[dict[str, Any] | None, str | None]:
    """Request knowledge base stats (/stats)."""
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{BACKEND_URL}/stats", headers=_base_headers())
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"Ошибка сервера ({exc.response.status_code})"
    except httpx.RequestError:
        return None, f"Бэкенд недоступен ({BACKEND_URL})"


def ingest_sample_docs() -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{BACKEND_URL}/ingest/sample", headers=_base_headers())
            if resp.is_success:
                return resp.json(), None
            return None, f"Ошибка ({resp.status_code}): {_extract_error_detail(resp)}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка: {type(exc).__name__}"


def ingest_file(
    uploaded_file: Any,
    *,
    doc_id: str | None,
    version: str,
    is_active: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    data: dict[str, Any] = {
        "version": version.strip() or "1.0",
        "is_active": str(is_active).lower(),
    }
    if doc_id and doc_id.strip():
        data["doc_id"] = doc_id.strip()

    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SEC) as client:
            resp = client.post(
                f"{BACKEND_URL}/ingest/file",
                files=files,
                data=data,
                headers=_base_headers(),
            )
            if resp.is_success:
                return resp.json(), None
            detail = _extract_error_detail(resp)
            return None, f"Ошибка индексации ({resp.status_code}): {detail}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка при загрузке файла: {type(exc).__name__}"


def ingest_url(
    url: str,
    *,
    doc_id: str | None,
    version: str,
    is_active: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    payload: dict[str, Any] = {
        "url": url.strip(),
        "version": version.strip() or "1.0",
        "is_active": is_active,
    }
    if doc_id and doc_id.strip():
        payload["doc_id"] = doc_id.strip()

    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SEC) as client:
            resp = client.post(
                f"{BACKEND_URL}/ingest/url",
                json=payload,
                headers=_base_headers(),
            )
            if resp.is_success:
                return resp.json(), None
            detail = _extract_error_detail(resp)
            return None, f"Ошибка индексации URL ({resp.status_code}): {detail}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка при отправке URL: {type(exc).__name__}"


def create_refund_ticket(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{BACKEND_URL}/returns",
                json=payload,
                headers=_base_headers(),
            )
            if resp.is_success:
                return resp.json(), None
            return None, f"Ошибка ({resp.status_code}): {_extract_error_detail(resp)}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка: {type(exc).__name__}"


def fetch_refund_tickets() -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{BACKEND_URL}/returns", headers=_base_headers())
            if resp.is_success:
                return resp.json(), None
            return None, f"Ошибка ({resp.status_code}): {_extract_error_detail(resp)}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка: {type(exc).__name__}"


def fetch_recent_logs(limit: int = 30) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{BACKEND_URL}/logs/recent",
                params={"limit": limit},
                headers=_base_headers(),
            )
            if resp.is_success:
                return resp.json(), None
            return None, f"Ошибка ({resp.status_code}): {_extract_error_detail(resp)}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка: {type(exc).__name__}"


def submit_feedback(
    trace_id: str,
    score: int,
    comment: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload: dict[str, Any] = {
            "trace_id": trace_id,
            "score": score,
            "session_id": st.session_state.session_id,
        }
        if comment:
            payload["comment"] = comment
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                f"{BACKEND_URL}/feedback",
                json=payload,
                headers=_base_headers(),
            )
            if resp.is_success:
                return resp.json(), None
            return None, f"Ошибка ({resp.status_code}): {_extract_error_detail(resp)}"
    except httpx.RequestError as exc:
        return None, f"Сетевая ошибка: {type(exc).__name__}"


def iter_sse_events(
    question: str,
    history: list[dict[str, str]],
    only_active: bool,
    top_n: int,
) -> Iterator[tuple[str, dict[str, Any]]]:
    payload = {
        "question": question,
        "history": history[-MAX_HISTORY_TURNS:],
        "only_active": only_active,
        "top_n": top_n,
        "session_id": st.session_state.session_id,
    }
    timeout = httpx.Timeout(connect=10.0, read=STREAM_TIMEOUT_SEC, write=15.0, pool=10.0)

    with (
        httpx.Client(timeout=timeout) as client,
        client.stream(
            "POST",
            f"{BACKEND_URL}/query/stream",
            json=payload,
            headers={**_base_headers(), "Accept": "text/event-stream"},
        ) as resp,
    ):
        if not resp.is_success:
            resp.read()
            yield ("error", {"code": resp.status_code, "detail": _extract_error_detail(resp)})
            return

        current_event = "message"
        data_lines: list[str] = []

        for raw_line in resp.iter_lines():
            line = raw_line.strip("\r")
            if not line:
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = {"raw": raw_data}
                    yield current_event, parsed
                    current_event = "message"
                    data_lines = []
                continue

            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())


def render_citations(citations: list[dict[str, Any]], *, refused: bool = False) -> None:
    if not citations:
        if refused:
            st.caption(
                "Запрос отклонён до генерации: релевантных источников выше порога не найдено."
            )
        return

    with st.expander(f"Источники и оценки поиска ({len(citations)})", expanded=False):
        for item in citations:
            cid = item.get("index", item.get("id", "?"))
            source = item.get("source", "unknown")
            doc_id = item.get("doc_id", "-")
            section = item.get("section_path", "General")
            version = item.get("version", "1.0")
            page = item.get("page")
            rerank_s = item.get("rerank_score", 0.0)
            rrf_s = item.get("rrf_score", 0.0)
            vec_s = f"{item['vector_score']:.3f}" if item.get("vector_score") is not None else "—"
            bm25_s = f"{item['bm25_score']:.2f}" if item.get("bm25_score") is not None else "—"
            snippet = item.get("snippet", "")

            page_str = f" · стр. {page}" if page is not None else ""
            st.markdown(
                f"**[{cid}] `{source}`** (`{doc_id}`, v{version}{page_str}) — *{section}*  \n"
                f"`Vector: {vec_s}` | `BM25: {bm25_s}` | "
                f"`RRF: {rrf_s:.4f}` | `Rerank: {rerank_s:.4f}`"
            )
            if snippet:
                st.caption(snippet)
            st.divider()


def render_metrics_and_warnings(
    trace_id: str | None,
    metrics: dict[str, Any] | None,
    warnings: list[str] | None,
) -> None:
    parts: list[str] = []
    if trace_id:
        parts.append(f"trace: {trace_id}")
    if metrics:
        if metrics.get("ttft_ms") is not None:
            parts.append(f"TTFT: {metrics['ttft_ms']:.0f} мс")
        if metrics.get("total_ms") is not None:
            parts.append(f"Всего: {metrics['total_ms']:.0f} мс")
        if metrics.get("total_tokens"):
            p_tok = metrics.get("prompt_tokens", 0)
            c_tok = metrics.get("completion_tokens", 0)
            parts.append(f"Токены: {metrics['total_tokens']} (in {p_tok} / out {c_tok})")
    if parts:
        st.caption(" · ".join(parts))

    if warnings:
        for warn in warnings:
            st.warning(warn, icon="⚠️")


def render_role_switcher() -> dict[str, Any] | None:
    """Render 3 role buttons (Админ / Продавец / Покупатель) and return backend RBAC caps."""
    st.subheader("Роль пользователя (RBAC)")
    c1, c2, c3 = st.columns(3)
    for col, role_key, icon in [
        (c1, "admin", "🛡️"),
        (c2, "seller", "🧾"),
        (c3, "buyer", "🛒"),
    ]:
        is_active_role = st.session_state.user_role == role_key
        btn_type = "primary" if is_active_role else "secondary"
        if col.button(
            f"{icon} {ROLE_LABELS[role_key]}",
            key=f"role_btn_{role_key}",
            type=btn_type,
            use_container_width=True,
        ):
            st.session_state.user_role = role_key
            st.rerun()

    st.caption(ROLE_DESCRIPTIONS[st.session_state.user_role])
    return fetch_auth_me()


def render_sidebar(role_caps: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.header("База знаний")

        stats, err = fetch_stats()
        if err:
            st.error(err)
        elif stats:
            col1, col2, col3 = st.columns(3)
            col1.metric("Всего док.", stats.get("documents_count", 0))
            col2.metric("Активных", stats.get("active_documents_count", 0))
            col3.metric("Чанков", stats.get("chunks_count", 0))
            model_name = stats.get("llm_model", "-")
            provider = stats.get("llm_provider", "-")
            configured = stats.get("llm_model_configured", False)
            status_suffix = "" if configured else " (проверьте .env)"
            lf_state = "активен" if stats.get("langfuse_enabled") else "выключен"
            st.caption(
                f"Модель: `{model_name}` (`{provider}`){status_suffix} · "
                f"Langfuse: `{lf_state}` · Сессия: `{st.session_state.session_id}`"
            )

        can_ingest = (
            bool(role_caps.get("can_ingest"))
            if role_caps is not None
            else (st.session_state.user_role == "admin")
        )

        if can_ingest:
            if st.button("Загрузить демо-документы", use_container_width=True):
                with st.spinner("Индексация демо-базы..."):
                    items, sample_err = ingest_sample_docs()
                if sample_err:
                    st.error(sample_err)
                elif items is not None:
                    upd = sum(1 for i in items if i.get("status") in {"indexed", "updated"})
                    unch = sum(1 for i in items if i.get("status") == "unchanged")
                    st.success(f"Обновлено/добавлено: {upd}, без изменений: {unch}.")
                    st.rerun()

            st.divider()
            st.subheader("Индексация документов (Админ)")
            tab_file, tab_url = st.tabs(["Файл (PDF / MD / TXT)", "Ссылка (URL)"])

            with tab_file:
                uploaded = st.file_uploader(
                    "Выберите файл",
                    type=["pdf", "md", "markdown", "txt"],
                    accept_multiple_files=False,
                )
                file_doc_id = st.text_input("doc_id (опционально)", key="file_doc_id")
                file_version = st.text_input("Версия", value="1.0", key="file_version")
                file_active = st.checkbox("Актуальная версия", value=True, key="file_active")

                if st.button(
                    "Нарезать и проиндексировать",
                    disabled=uploaded is None,
                    use_container_width=True,
                ):
                    with st.spinner("Нарезка в чанки и индексация..."):
                        res, ingest_err = ingest_file(
                            uploaded,
                            doc_id=file_doc_id,
                            version=file_version,
                            is_active=file_active,
                        )
                    if ingest_err:
                        st.error(ingest_err)
                    elif res:
                        st.success(res.get("message", "Готово"))

            with tab_url:
                url_input = st.text_input("URL статьи", placeholder="https://example.com/docs")
                url_doc_id = st.text_input("doc_id (опционально)", key="url_doc_id")
                url_version = st.text_input("Версия", value="1.0", key="url_version")
                url_active = st.checkbox("Актуальная версия", value=True, key="url_active")

                if st.button(
                    "Индексировать URL",
                    disabled=not url_input.strip(),
                    use_container_width=True,
                ):
                    with st.spinner("Загрузка и индексация URL..."):
                        res, ingest_err = ingest_url(
                            url_input,
                            doc_id=url_doc_id,
                            version=url_version,
                            is_active=url_active,
                        )
                    if ingest_err:
                        st.error(ingest_err)
                    elif res:
                        st.success(res.get("message", "Готово"))
        else:
            st.info(
                "Загрузка и нарезка документов в чанки доступна только роли **Админ** "
                "(проверяется на бэкенде FastAPI)."
            )

        st.divider()
        st.session_state.only_active = st.checkbox(
            "Искать только в актуальных версиях",
            value=st.session_state.only_active,
        )
        st.session_state.top_n = st.slider(
            "Top-N источников для LLM",
            min_value=1,
            max_value=8,
            value=st.session_state.top_n,
        )

        if st.button("Обновить статистику", use_container_width=True):
            st.rerun()
        if st.button("Очистить историю чата", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = f"chat-{uuid.uuid4().hex[:12]}"
            st.session_state.feedback_sent = {}
            st.rerun()


def render_feedback_controls(trace_id: str | None, key_prefix: str) -> None:
    if not trace_id:
        return
    existing = st.session_state.feedback_sent.get(trace_id)
    if existing is not None:
        label = "👍 Полезный ответ" if existing == 1 else "👎 Требует доработки"
        st.caption(f"Ваша оценка: {label}")
        return
    c1, c2, _ = st.columns([1, 1, 6])
    if c1.button("👍", key=f"{key_prefix}_up_{trace_id}", help="Ответ точный и полезный"):
        res, err = submit_feedback(trace_id, 1)
        if err:
            st.error(err)
        elif res:
            st.session_state.feedback_sent[trace_id] = 1
            st.rerun()
    if c2.button("👎", key=f"{key_prefix}_down_{trace_id}", help="Ответ неточный или с ошибкой"):
        res, err = submit_feedback(trace_id, -1)
        if err:
            st.error(err)
        elif res:
            st.session_state.feedback_sent[trace_id] = -1
            st.rerun()


def render_chat_tab() -> None:
    """Render RAG chat history and streaming input."""
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("citations", []), refused=msg.get("refused", False))
                render_metrics_and_warnings(
                    msg.get("trace_id"), msg.get("metrics"), msg.get("warnings")
                )
                render_feedback_controls(msg.get("trace_id"), key_prefix=f"hist_{idx}")

    question = st.chat_input("Задайте вопрос по базе знаний...")
    if not question:
        return

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["role"] in {"user", "assistant"} and m.get("content")
    ][-MAX_HISTORY_TURNS:]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        accumulated_tokens: list[str] = []
        citations: list[dict[str, Any]] = []
        refused = False
        trace_id: str | None = None
        metrics: dict[str, Any] | None = None
        warnings: list[str] = []
        error_message: str | None = None

        try:
            for event_name, data in iter_sse_events(
                question=question,
                history=history_payload,
                only_active=st.session_state.only_active,
                top_n=st.session_state.top_n,
            ):
                if event_name == "metadata":
                    trace_id = data.get("trace_id")
                    citations = data.get("citations", [])
                    refused = bool(data.get("refused", False))
                    if data.get("rewritten_query"):
                        st.caption(f"Поисковый запрос: *{data['rewritten_query']}*")
                elif event_name == "token":
                    chunk_text = data.get("text", "")
                    if chunk_text:
                        accumulated_tokens.append(chunk_text)
                        text_placeholder.markdown("".join(accumulated_tokens) + "▌")
                elif event_name == "done":
                    metrics = data.get("metrics")
                    warnings = data.get("validation_warnings", [])
                    if data.get("blocked"):
                        blocked_msg = "Ответ заблокирован системой безопасности."
                        accumulated_tokens = [data.get("validated_answer", blocked_msg)]
                        citations = []
                        refused = True
                    elif data.get("validated_answer"):
                        accumulated_tokens = [data["validated_answer"]]
                elif event_name == "error":
                    code = data.get("code", 500)
                    detail = data.get("detail", "Ошибка при обработке запроса.")
                    if code == 402:
                        error_message = f"Недостаточно баланса API (402): {detail}"
                    elif code == 409:
                        error_message = f"Конфликт запроса (409): {detail}"
                    elif code == 429:
                        error_message = f"Превышен лимит запросов (429): {detail}"
                    else:
                        error_message = f"Ошибка сервера ({code}): {detail}"
                    break
        except httpx.RequestError as exc:
            error_message = f"Потеряно соединение с бэкендом: {type(exc).__name__}"

        if error_message:
            text_placeholder.error(error_message)
            final_answer = f"Ошибка: {error_message}"
        else:
            final_answer = "".join(accumulated_tokens).strip()
            text_placeholder.markdown(final_answer)
            render_citations(citations, refused=refused)
            render_metrics_and_warnings(trace_id, metrics, warnings)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer,
                "citations": citations,
                "refused": refused,
                "trace_id": trace_id,
                "metrics": metrics,
                "warnings": warnings,
            }
        )
        render_feedback_controls(trace_id, key_prefix="live")


def render_refunds_tab() -> None:
    """Render refund ticket creation form (for seller/admin) and ticket list."""
    st.subheader("Оформление заявки на возврат")
    st.caption(
        "Правила регламента v2.0 проверяются детерминированно на бэкенде: "
        "сумма > 100 000 ₽ или просрочка окна тарифа требуют подтверждения контролёра (HITL)."
    )

    with st.form("refund_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        order_id = c1.text_input("Номер заказа", value="ORD-2026-1042")
        customer_email = c2.text_input("Email покупателя", value="client@example.com")

        c3, c4, c5 = st.columns(3)
        tariff = c3.selectbox("Тариф", options=["Базовый", "Премиум", "Корпоративный"])
        amount_rub = c4.number_input(
            "Сумма возврата (₽)", min_value=1.0, value=15000.0, step=1000.0
        )
        days_since = c5.number_input("Дней с оплаты", min_value=0, max_value=365, value=5)

        reason = st.text_area(
            "Причина возврата",
            value="Технический сбой при оплате / дублирование списания.",
        )
        idem_key = st.text_input(
            "Idempotency-Key (опционально, защита от дубля)",
            value="",
            placeholder="Оставьте пустым для автогенерации",
        )
        submitted = st.form_submit_button("Создать заявку на возврат", type="primary")

    if submitted:
        payload: dict[str, Any] = {
            "order_id": order_id.strip(),
            "customer_email": customer_email.strip(),
            "tariff": tariff,
            "amount_rub": float(amount_rub),
            "days_since_purchase": int(days_since),
            "reason": reason.strip(),
        }
        if idem_key.strip():
            payload["idempotency_key"] = idem_key.strip()

        res, err = create_refund_ticket(payload)
        if err:
            st.error(err)
        elif res:
            t = res["ticket"]
            if res.get("idempotent_replay"):
                st.info(f"Повторный запрос (Idempotency-Key): возвращена заявка {t['ticket_id']}.")
            elif t["requires_hitl"]:
                st.warning(f"Заявка {t['ticket_id']} ({t['status']}): {t['policy_note']}")
            else:
                st.success(
                    f"Заявка {t['ticket_id']} одобрена ({t['operation_code']}): {t['policy_note']}"
                )

    st.divider()
    st.subheader("Журнал заявок на возврат")
    tickets, list_err = fetch_refund_tickets()
    if list_err:
        st.error(list_err)
    elif not tickets:
        st.caption("Заявок пока нет.")
    else:
        for t in tickets:
            badge = "🟡 Требует HITL" if t["requires_hitl"] else "🟢 Одобрена"
            st.markdown(
                f"**{t['ticket_id']}** · {badge} · Заказ `{t['order_id']}` · "
                f"`{t['tariff']}` · **{t['amount_rub']:,.0f} ₽** · код `{t['operation_code']}`  \n"
                f"Оформил: `{t['created_by_role']}` · {t['policy_note']}"
            )
            st.caption(f"Причина: {t['reason']} | idempotency_key: `{t['idempotency_key']}`")


_RAG_TRACE_STAGES = frozenset(
    {
        "query_start",
        "stream_start",
        "rewrite_query",
        "rewrite_skipped",
        "retrieve",
        "llm_prompt",
        "refuse",
        "complete",
        "stream_complete",
    }
)


def _group_rag_traces(entries: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group newest-first log entries by trace_id for RAG query inspection."""
    traces: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        tid = entry.get("trace_id")
        stage = entry.get("stage")
        if not tid or stage not in _RAG_TRACE_STAGES:
            continue
        traces.setdefault(str(tid), []).append(entry)
    for tid in traces:
        traces[tid].reverse()  # chronological order within a trace
    return traces


def _render_trace_inspector(entries: list[dict[str, Any]]) -> None:
    traces = _group_rag_traces(entries)
    if not traces:
        st.info("Запросов к чату RAG в последних логах пока нет.")
        return

    trace_ids = list(traces.keys())
    selected_tid = st.selectbox("Выберите запрос (trace_id)", options=trace_ids, index=0)
    events = traces[selected_tid]
    by_stage = {str(ev.get("stage")): ev for ev in events}

    st.markdown("#### 1. Маленькая LLM (переформулировка вопроса)")
    if "rewrite_query" in by_stage:
        rw = by_stage["rewrite_query"]
        st.markdown(
            f"- **Модель:** `{rw.get('model', '-')}`  \n"
            f"- **Исходный вопрос:** {rw.get('original_question', '—')}  \n"
            f"- **Итоговый поисковый запрос:** `{rw.get('rewritten_query', '—')}`"
        )
        st.caption("Что именно пришло на вход маленькой LLM (history + вопрос):")
        st.code(str(rw.get("rewrite_input_prompt", "")), language="text")
    elif "rewrite_skipped" in by_stage:
        rs = by_stage["rewrite_skipped"]
        st.info(
            f"Маленькая LLM не вызывалась (`{rs.get('reason', 'empty_history')}`): "
            f"история диалога пуста, в поиск ушёл исходный вопрос: «{rs.get('original_question', '')}»."
        )
    else:
        st.caption("Данные этапа переформулировки отсутствуют.")

    st.markdown("#### 2. Топ-чанки после поиска и реранкера")
    ret = by_stage.get("retrieve")
    candidates = ret.get("candidates", []) if ret else []
    if candidates:
        st.dataframe(candidates, use_container_width=True, hide_index=True)
    else:
        st.warning("Кандидаты не найдены (`candidates: []`).")

    st.markdown("#### 3. Динамическая часть промпта для основной LLM")
    if "llm_prompt" in by_stage:
        lp = by_stage["llm_prompt"]
        st.caption(
            f"Модель: `{lp.get('model', '-')}` · Источников в `<sources>`: `{lp.get('sources_count', 0)}`"
        )
        st.code(str(lp.get("dynamic_prompt", "")), language="xml")
    elif "refuse" in by_stage:
        st.info(
            f"Основная LLM не вызывалась — сработал отказ (`{by_stage['refuse'].get('reason', '')}`)."
        )
    else:
        st.caption(
            "Запись `llm_prompt` отсутствует (возможно, запрос выполнен до обновления логгера)."
        )

    st.markdown("#### 4. Конечные чанки, использованные в ответе")
    comp = by_stage.get("stream_complete") or by_stage.get("complete")
    if comp:
        used_cits = comp.get("used_citations", [])
        used_chunks = comp.get("used_chunks", [])
        if comp.get("refused"):
            st.warning("Ответ отклонён / заблокирован (`refused=true`).")
        elif used_chunks:
            st.success(f"Модель сослалась на источники: {', '.join(f'[{i}]' for i in used_cits)}")
            st.dataframe(used_chunks, use_container_width=True, hide_index=True)
        else:
            st.info(f"Сноски `[N]` в тексте ответа не найдены (`used_citations={used_cits}`).")


def render_logs_tab() -> None:
    """Render structured JSON logs & RAG prompt/chunk inspector (admin only)."""
    st.subheader("Системные логи и инспектор промптов")
    if st.button("Обновить логи"):
        st.rerun()
    data, err = fetch_recent_logs(limit=100)
    if err:
        st.error(err)
        return
    if data:
        st.caption(f"Файл логов на сервере: `{data.get('log_file')}`")
        entries = data.get("entries", [])
        if not entries:
            st.info("Записей пока нет.")
        else:
            _render_trace_inspector(entries)
            with st.expander("Все сырые записи (JSONL)", expanded=False):
                st.json(entries)


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Knowledge Assistant",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()

    role_caps = render_role_switcher()
    render_sidebar(role_caps)

    current_role = st.session_state.user_role
    st.title(f"Hybrid RAG Knowledge Assistant — {ROLE_LABELS[current_role]}")

    can_refund = (
        bool(role_caps.get("can_create_refunds"))
        if role_caps is not None
        else current_role in {"admin", "seller"}
    )
    can_logs = (
        bool(role_caps.get("can_view_logs")) if role_caps is not None else (current_role == "admin")
    )

    if can_logs:
        tab_chat, tab_refunds, tab_logs = st.tabs(
            ["💬 Чат по базе знаний", "🧾 Заявки на возврат", "📜 Логи проекта"]
        )
        with tab_chat:
            render_chat_tab()
        with tab_refunds:
            render_refunds_tab()
        with tab_logs:
            render_logs_tab()
    elif can_refund:
        tab_chat, tab_refunds = st.tabs(["💬 Чат по базе знаний", "🧾 Заявки на возврат"])
        with tab_chat:
            render_chat_tab()
        with tab_refunds:
            render_refunds_tab()
    else:
        render_chat_tab()


if __name__ == "__main__":
    main()
