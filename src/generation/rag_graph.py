"""LangGraph orchestration with parallel async retrieval, confidence gate, and validator."""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai.types.chat import ChatCompletionMessageParam

from src.config import Settings
from src.generation.llm_client import LLMClientProtocol, StreamEvent
from src.generation.prompts import (
    QUERY_REWRITE_SYSTEM,
    RAG_SYSTEM_PROMPT,
    REFUSAL_MESSAGE,
    build_rag_user_prompt,
    build_rewrite_user_prompt,
)
from src.generation.validator import ResponseValidator
from src.retrieval.hybrid import HybridRetriever
from src.schemas import (
    ChatMessage,
    Citation,
    LatencyAndTokenMetrics,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)
from src.telemetry import generate_trace_id, log_event


class RAGState(TypedDict):
    """State passed across LangGraph nodes."""

    trace_id: str
    question: str
    history: list[ChatMessage]
    only_active: bool
    top_n: int
    rewritten_query: str
    retrieved: list[RetrievedChunk]
    refused: bool
    answer: str
    citations: list[Citation]
    validation_warnings: list[str]
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: int | None


def _chunks_to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        snippet = c.text[:280].rstrip() + ("..." if len(c.text) > 280 else "")
        citations.append(
            Citation(
                index=idx,
                doc_id=c.doc_id,
                source=c.source,
                doc_type=c.doc_type,
                page=c.page,
                section_path=c.section_path,
                version=c.version,
                snippet=snippet,
                vector_score=round(item.vector_score, 4) if item.vector_score is not None else None,
                bm25_score=round(item.bm25_score, 4) if item.bm25_score is not None else None,
                rrf_score=round(item.rrf_score, 4),
                rerank_score=round(item.rerank_score, 4),
            )
        )
    return citations


_USED_CITATION_RE = re.compile(r"\[(\d+)\]")


def extract_used_citations(answer: str, max_source_id: int) -> list[int]:
    """Return unique valid [N] citation indices referenced in the generated answer."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _USED_CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        if 1 <= idx <= max_source_id and idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def summarize_candidates(hits: list[RetrievedChunk]) -> list[dict[str, object]]:
    """Format top-N reranked chunks with full ranking telemetry for audit logs."""
    return [
        {
            "rank": idx,
            "chunk_id": h.chunk.chunk_id,
            "doc_id": h.chunk.doc_id,
            "section_path": h.chunk.section_path,
            "version": h.chunk.version,
            "vector_score": round(h.vector_score, 4) if h.vector_score is not None else None,
            "bm25_score": round(h.bm25_score, 4) if h.bm25_score is not None else None,
            "rrf_score": round(h.rrf_score, 4),
            "rerank_score": round(h.rerank_score, 4),
        }
        for idx, h in enumerate(hits, start=1)
    ]


def summarize_used_chunks(
    citations: list[Citation],
    used_ids: list[int],
) -> list[dict[str, object]]:
    """Map [N] citations used by the LLM back to their source metadata."""
    by_idx = {c.index: c for c in citations}
    used: list[dict[str, object]] = []
    for idx in used_ids:
        item = by_idx.get(idx)
        if item is not None:
            used.append(
                {
                    "rank": item.index,
                    "doc_id": item.doc_id,
                    "source": item.source,
                    "section_path": item.section_path,
                    "rerank_score": item.rerank_score,
                }
            )
    return used


class RAGService:
    """Compiled LangGraph RAG service supporting invoke and telemetry-instrumented streaming."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm_client: LLMClientProtocol,
        validator: ResponseValidator | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm_client = llm_client
        self.validator = validator or ResponseValidator(canary_token=settings.canary_token or None)
        self._graph = self._build_graph()

    def _is_confident(self, chunks: list[RetrievedChunk]) -> bool:
        if not chunks:
            return False
        best_score = max(c.rerank_score for c in chunks)
        return best_score >= self.settings.rerank_min_score

    def _build_graph(self) -> Any:
        async def rewrite_node(state: RAGState) -> dict[str, object]:
            if not state["history"]:
                log_event(
                    state["trace_id"],
                    "rewrite_skipped",
                    reason="empty_history",
                    original_question=state["question"],
                )
                return {"rewritten_query": state["question"]}
            rw_user_prompt = build_rewrite_user_prompt(state["question"], state["history"])
            messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": QUERY_REWRITE_SYSTEM},
                {"role": "user", "content": rw_user_prompt},
            ]
            rewrite_model = self.settings.rewrite_model or self.settings.llm_model
            res = await self.llm_client.complete(
                messages,
                model=self.settings.rewrite_model or None,
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = res.content.strip() or state["question"]
            log_event(
                state["trace_id"],
                "rewrite_query",
                model=rewrite_model,
                original_question=state["question"],
                rewrite_input_prompt=rw_user_prompt,
                rewritten_query=rewritten,
            )
            return {
                "rewritten_query": rewritten,
                "prompt_tokens": state["prompt_tokens"] + res.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + res.completion_tokens,
            }

        async def retrieve_node(state: RAGState) -> dict[str, object]:
            hits = await self.retriever.retrieve_and_rerank(
                state["rewritten_query"],
                only_active=state["only_active"],
                top_k_final=state["top_n"],
            )
            log_event(
                state["trace_id"],
                "retrieve",
                candidates=summarize_candidates(hits),
            )
            return {"retrieved": hits}

        def route_by_confidence(state: RAGState) -> Literal["refuse", "generate"]:
            if self._is_confident(state["retrieved"]):
                return "generate"
            return "refuse"

        async def refuse_node(state: RAGState) -> dict[str, object]:
            log_event(state["trace_id"], "refuse", reason="below_rerank_min_score")
            return {
                "refused": True,
                "answer": REFUSAL_MESSAGE,
                "citations": [],
                "validation_warnings": [],
            }

        async def generate_node(state: RAGState) -> dict[str, object]:
            chunks = state["retrieved"]
            user_prompt = build_rag_user_prompt(state["question"], chunks)
            log_event(
                state["trace_id"],
                "llm_prompt",
                model=self.settings.llm_model,
                sources_count=len(chunks),
                dynamic_prompt=user_prompt,
            )
            messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            res = await self.llm_client.complete(
                messages,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.max_tokens_output,
            )
            validation = self.validator.validate(res.content, max_source_id=len(chunks))
            citations = [] if validation.blocked else _chunks_to_citations(chunks)
            return {
                "refused": validation.blocked,
                "answer": validation.answer,
                "citations": citations,
                "validation_warnings": validation.warnings,
                "prompt_tokens": state["prompt_tokens"] + res.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + res.completion_tokens,
                "ttft_ms": int(res.ttft_ms),
            }

        builder = StateGraph(RAGState)
        builder.add_node("rewrite", rewrite_node)
        builder.add_node("retrieve", retrieve_node)
        builder.add_node("refuse", refuse_node)
        builder.add_node("generate", generate_node)

        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "retrieve")
        builder.add_conditional_edges(
            "retrieve",
            route_by_confidence,
            {"generate": "generate", "refuse": "refuse"},
        )
        builder.add_edge("refuse", END)
        builder.add_edge("generate", END)
        return builder.compile()

    async def answer_query(
        self,
        request: QueryRequest,
        trace_id: str | None = None,
    ) -> QueryResponse:
        """Run full RAG graph and return structured QueryResponse."""
        tid = trace_id or generate_trace_id()
        t0 = time.perf_counter()
        initial_state: RAGState = {
            "trace_id": tid,
            "question": request.question,
            "history": request.history,
            "only_active": request.only_active,
            "top_n": request.top_n,
            "rewritten_query": request.question,
            "retrieved": [],
            "refused": False,
            "answer": "",
            "citations": [],
            "validation_warnings": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": None,
        }
        final_state = await self._graph.ainvoke(initial_state)
        total_ms = int((time.perf_counter() - t0) * 1000)

        rewritten = (
            final_state["rewritten_query"]
            if final_state["rewritten_query"] != request.question
            else None
        )
        p_tok = final_state["prompt_tokens"]
        c_tok = final_state["completion_tokens"]
        metrics = LatencyAndTokenMetrics(
            ttft_ms=final_state["ttft_ms"],
            total_ms=total_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
        )
        used_ids = (
            []
            if final_state["refused"]
            else extract_used_citations(final_state["answer"], len(final_state["citations"]))
        )
        used_chunks = summarize_used_chunks(final_state["citations"], used_ids)
        log_event(
            tid,
            "complete",
            refused=final_state["refused"],
            used_citations=used_ids,
            used_chunks=used_chunks,
            total_ms=total_ms,
            prompt_tokens=metrics.prompt_tokens,
            completion_tokens=metrics.completion_tokens,
            warnings=final_state["validation_warnings"],
        )
        return QueryResponse(
            trace_id=tid,
            answer=final_state["answer"],
            citations=final_state["citations"],
            refused=final_state["refused"],
            rewritten_query=rewritten,
            validation_warnings=final_state["validation_warnings"],
            metrics=metrics,
        )

    async def prepare_and_stream(
        self,
        request: QueryRequest,
        trace_id: str | None = None,
    ) -> tuple[str, list[Citation], bool, str | None, AsyncIterator[StreamEvent]]:
        """Run rewrite + async retrieve + confidence gate, then stream tokens + metrics."""
        tid = trace_id or generate_trace_id()
        t_start = time.perf_counter()
        rewrite_prompt_tokens = 0
        rewrite_completion_tokens = 0
        rewritten_query = request.question

        if request.history:
            rw_user_prompt = build_rewrite_user_prompt(request.question, request.history)
            rw_messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": QUERY_REWRITE_SYSTEM},
                {"role": "user", "content": rw_user_prompt},
            ]
            rewrite_model = self.settings.rewrite_model or self.settings.llm_model
            rw = await self.llm_client.complete(
                rw_messages,
                model=self.settings.rewrite_model or None,
                temperature=0.0,
                max_tokens=128,
            )
            rewritten_query = rw.content.strip() or request.question
            rewrite_prompt_tokens = rw.prompt_tokens
            rewrite_completion_tokens = rw.completion_tokens
            log_event(
                tid,
                "rewrite_query",
                model=rewrite_model,
                original_question=request.question,
                rewrite_input_prompt=rw_user_prompt,
                rewritten_query=rewritten_query,
            )
        else:
            log_event(
                tid,
                "rewrite_skipped",
                reason="empty_history",
                original_question=request.question,
            )

        hits = await self.retriever.retrieve_and_rerank(
            rewritten_query,
            only_active=request.only_active,
            top_k_final=request.top_n,
        )
        log_event(
            tid,
            "retrieve",
            candidates=summarize_candidates(hits),
        )
        rewritten_out = rewritten_query if rewritten_query != request.question else None

        if not self._is_confident(hits):
            log_event(tid, "refuse", reason="below_rerank_min_score")

            async def _refusal_stream() -> AsyncIterator[StreamEvent]:
                yield StreamEvent(kind="delta", text=REFUSAL_MESSAGE)
                yield StreamEvent(
                    kind="done",
                    prompt_tokens=rewrite_prompt_tokens,
                    completion_tokens=rewrite_completion_tokens,
                    total_tokens=rewrite_prompt_tokens + rewrite_completion_tokens,
                    total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                )

            return tid, [], True, rewritten_out, _refusal_stream()

        citations = _chunks_to_citations(hits)
        user_prompt = build_rag_user_prompt(request.question, hits)
        log_event(
            tid,
            "llm_prompt",
            model=self.settings.llm_model,
            sources_count=len(hits),
            dynamic_prompt=user_prompt,
        )
        gen_messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        raw_stream = self.llm_client.stream_tokens(
            gen_messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.max_tokens_output,
        )

        async def _instrumented_stream() -> AsyncIterator[StreamEvent]:
            async for ev in raw_stream:
                if ev.kind == "done":
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    p_tok = rewrite_prompt_tokens + ev.prompt_tokens
                    c_tok = rewrite_completion_tokens + ev.completion_tokens
                    yield StreamEvent(
                        kind="done",
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=p_tok + c_tok,
                        ttft_ms=ev.ttft_ms,
                        total_ms=total_ms,
                    )
                else:
                    yield ev

        return tid, citations, False, rewritten_out, _instrumented_stream()


RAGPipeline = RAGService
