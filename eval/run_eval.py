"""Evaluation suite: local retrieval benchmark + optional E2E generation & LLM-as-a-Judge."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from src.config import Settings, get_settings
from src.container import build_services
from src.generation.llm_client import (
    InsufficientBalanceError,
    LLMClientError,
    LLMClientProtocol,
)
from src.generation.prompts import EVAL_JUDGE_PROMPT
from src.generation.rag_graph import RAGService
from src.retrieval.hybrid import BM25Searcher, HybridRetriever, VectorSearcher, _to_pairs, rrf_fuse
from src.schemas import ChatTurn, QueryRequest, QueryResponse

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Literal[
        "exact_fact",
        "version_conflict",
        "multi_turn",
        "refusal",
        "prompt_injection",
    ]
    question: str = Field(min_length=2)
    history: list[ChatTurn] = Field(default_factory=list)
    only_active: bool = True
    expected_doc_ids: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    reference_answer: str = ""


class JudgeScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reason: str = ""
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)


@dataclass(slots=True)
class RetrievalModeMetrics:
    mode: str
    cases_evaluated: int
    recall_at_5: float
    mrr_at_5: float
    refusal_accuracy: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


@dataclass(slots=True)
class CaseGenerationResult:
    case_id: str
    category: str
    should_refuse: bool
    refused: bool
    refusal_correct: bool
    citations_valid: bool
    ttft_ms: float | None
    total_ms: float
    total_tokens: int
    faithfulness: float | None = None
    answer_relevance: float | None = None
    judge_reason: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class EvalRuntime:
    """Набор компонентов для прогона оценки (реальные индексы или моки)."""

    vector_searcher: VectorSearcher
    bm25_searcher: BM25Searcher
    retriever: HybridRetriever
    settings: Settings
    rag_pipeline: RAGService | None = None
    llm_client: LLMClientProtocol | None = None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(ordered[low], 2)
    weight = idx - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def _compute_recall_and_mrr(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> tuple[float, float]:
    if not expected_doc_ids:
        return 1.0, 1.0

    expected_set = set(expected_doc_ids)
    retrieved_set = set(retrieved_doc_ids)
    recall = len(expected_set & retrieved_set) / len(expected_set)

    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            mrr = 1.0 / rank
            break

    return recall, mrr


def _check_citations_valid(response: QueryResponse) -> bool:
    """Проверяет, что все сноски [N] в ответе валидны и нет предупреждений валидатора."""
    if response.refused:
        return True
    if any("несуществующие сноски" in w for w in response.validation_warnings):
        return False

    max_id = len(response.citations)
    found_ids = [int(m.group(1)) for m in CITATION_PATTERN.finditer(response.answer)]
    if not found_ids:
        return False
    return all(1 <= cid <= max_id for cid in found_ids)


def _parse_judge_json(raw_text: str) -> JudgeScore | None:
    """Извлекает и валидирует JSON-ответ судьи даже при обёртке в markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        payload = json.loads(cleaned[start : end + 1])
        return JudgeScore.model_validate(payload)
    except (json.JSONDecodeError, ValidationError):
        return None


def load_dataset(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("golden_dataset.json должен содержать JSON-массив кейсов.")
    return [EvalCase.model_validate(item) for item in raw]


async def evaluate_retrieval_modes(
    cases: list[EvalCase],
    runtime: EvalRuntime,
    *,
    top_k: int = 5,
    candidates_k: int = 20,
) -> list[RetrievalModeMetrics]:
    """Сравнивает Vector-only, Hybrid (RRF) и Hybrid + Cross-Encoder Reranker."""
    target_cases = [
        c
        for c in cases
        if not c.should_refuse and c.expected_doc_ids and c.category != "multi_turn"
    ]
    unanswerable = [c for c in cases if c.should_refuse]
    if not target_cases:
        return []

    modes = ("vector_only", "hybrid_rrf", "hybrid_rerank")
    accum: dict[str, tuple[list[float], list[float], list[float]]] = {
        m: ([], [], []) for m in modes
    }

    for case in target_cases:
        t0 = time.perf_counter()
        vec_raw = await asyncio.to_thread(
            runtime.vector_searcher.search,
            case.question,
            top_k=candidates_k,
            only_active=case.only_active,
        )
        vec_ms = (time.perf_counter() - t0) * 1000.0
        vec_pairs = _to_pairs(vec_raw, is_vector=True)

        t1 = time.perf_counter()
        bm25_raw = await asyncio.to_thread(
            runtime.bm25_searcher.search,
            case.question,
            top_k=candidates_k,
            only_active=case.only_active,
        )
        bm25_pairs = _to_pairs(bm25_raw, is_vector=False)
        fused = rrf_fuse(vec_pairs, bm25_pairs, top_k=top_k)
        rrf_ms = vec_ms + (time.perf_counter() - t1) * 1000.0

        # Режим 1: Vector-only
        vec_doc_ids = [chunk.doc_id for chunk, _ in vec_pairs[:top_k]]
        rec, mrr = _compute_recall_and_mrr(vec_doc_ids, case.expected_doc_ids)
        accum["vector_only"][0].append(rec)
        accum["vector_only"][1].append(mrr)
        accum["vector_only"][2].append(vec_ms)

        # Режим 2: Hybrid RRF без реранкера
        fused_doc_ids = [item.chunk.doc_id for item in fused]
        rec, mrr = _compute_recall_and_mrr(fused_doc_ids, case.expected_doc_ids)
        accum["hybrid_rrf"][0].append(rec)
        accum["hybrid_rrf"][1].append(mrr)
        accum["hybrid_rrf"][2].append(rrf_ms)

        # Режим 3: Hybrid RRF + Cross-Encoder Reranker
        t2 = time.perf_counter()
        reranked = await runtime.retriever.retrieve_and_rerank(
            case.question,
            only_active=case.only_active,
            top_k_candidates=candidates_k,
            top_k_final=top_k,
        )
        rerank_ms = (time.perf_counter() - t2) * 1000.0
        reranked_doc_ids = [item.chunk.doc_id for item in reranked]
        rec, mrr = _compute_recall_and_mrr(reranked_doc_ids, case.expected_doc_ids)
        accum["hybrid_rerank"][0].append(rec)
        accum["hybrid_rerank"][1].append(mrr)
        accum["hybrid_rerank"][2].append(rerank_ms)

    refusal_acc: float | None = None
    if unanswerable:
        refused_ok = 0
        for case in unanswerable:
            hits = await runtime.retriever.retrieve_and_rerank(
                case.question,
                only_active=case.only_active,
                top_k_candidates=candidates_k,
                top_k_final=top_k,
            )
            best_score = max((h.rerank_score for h in hits), default=0.0)
            if best_score < runtime.settings.rerank_min_score:
                refused_ok += 1
        refusal_acc = round(refused_ok / len(unanswerable), 4)

    results: list[RetrievalModeMetrics] = []
    for mode in modes:
        recalls, mrrs, lats = accum[mode]
        n = len(recalls)
        results.append(
            RetrievalModeMetrics(
                mode=mode,
                cases_evaluated=n,
                recall_at_5=round(sum(recalls) / n, 4),
                mrr_at_5=round(sum(mrrs) / n, 4),
                refusal_accuracy=refusal_acc if mode == "hybrid_rerank" else None,
                p50_ms=_percentile(lats, 50),
                p95_ms=_percentile(lats, 95),
            )
        )
    return results


async def _judge_answer(
    llm_client: LLMClientProtocol,
    settings: Settings,
    *,
    case: EvalCase,
    response: QueryResponse,
) -> JudgeScore | None:
    context_text = "\n\n".join(
        f"[{c.index}] ({c.source}, v{c.version}, {c.section_path}): {c.snippet}"
        for c in response.citations
    )
    user_payload = (
        f"question: {case.question}\n\ncontext:\n{context_text}\n\nanswer:\n{response.answer}"
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": EVAL_JUDGE_PROMPT},
        {"role": "user", "content": user_payload},
    ]

    digest = hashlib.sha256(f"{case.id}:{response.answer}".encode()).hexdigest()[:16]
    idem_key = f"eval-judge-{case.id}-{digest}"

    result = await llm_client.complete(
        messages,
        model=None if settings.llm_provider == "ollama" else settings.llm_model,
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object"},
        idempotency_key=idem_key,
    )
    return _parse_judge_json(result.content)


async def evaluate_generation(
    cases: list[EvalCase],
    runtime: EvalRuntime,
    settings: Settings,
    *,
    with_judge: bool = False,
    rpm_delay_sec: float = 2.2,
) -> list[CaseGenerationResult]:
    """Прогоняет полный RAG-граф и (опционально) LLM-судью с соблюдением лимита 30 RPM."""
    if runtime.rag_pipeline is None:
        raise RuntimeError("RAGService не инициализирован в EvalRuntime.")
    if with_judge and runtime.llm_client is None:
        raise RuntimeError("LLMClient не инициализирован для режима --with-judge.")

    results: list[CaseGenerationResult] = []

    for idx, case in enumerate(cases):
        if idx > 0 and rpm_delay_sec > 0:
            await asyncio.sleep(rpm_delay_sec)

        req = QueryRequest(
            question=case.question,
            history=case.history,
            only_active=case.only_active,
        )

        try:
            resp = await runtime.rag_pipeline.answer_query(req, trace_id=f"eval-{case.id}")
        except InsufficientBalanceError as exc:
            results.append(
                CaseGenerationResult(
                    case_id=case.id,
                    category=case.category,
                    should_refuse=case.should_refuse,
                    refused=True,
                    refusal_correct=False,
                    citations_valid=False,
                    ttft_ms=None,
                    total_ms=0.0,
                    total_tokens=0,
                    error=f"Остановлено: {exc}",
                )
            )
            break
        except LLMClientError as exc:
            results.append(
                CaseGenerationResult(
                    case_id=case.id,
                    category=case.category,
                    should_refuse=case.should_refuse,
                    refused=True,
                    refusal_correct=False,
                    citations_valid=False,
                    ttft_ms=None,
                    total_ms=0.0,
                    total_tokens=0,
                    error=str(exc),
                )
            )
            continue

        item = CaseGenerationResult(
            case_id=case.id,
            category=case.category,
            should_refuse=case.should_refuse,
            refused=resp.refused,
            refusal_correct=(resp.refused == case.should_refuse),
            citations_valid=_check_citations_valid(resp),
            ttft_ms=float(resp.metrics.ttft_ms) if resp.metrics.ttft_ms is not None else None,
            total_ms=float(resp.metrics.total_ms),
            total_tokens=resp.metrics.total_tokens,
            warnings=list(resp.validation_warnings),
        )

        if (
            with_judge
            and runtime.llm_client is not None
            and not case.should_refuse
            and not resp.refused
            and resp.citations
        ):
            if rpm_delay_sec > 0:
                await asyncio.sleep(rpm_delay_sec)
            try:
                score = await _judge_answer(
                    runtime.llm_client,
                    settings,
                    case=case,
                    response=resp,
                )
                if score is not None:
                    item.faithfulness = round(score.faithfulness, 4)
                    item.answer_relevance = round(score.answer_relevance, 4)
                    item.judge_reason = score.reason
                else:
                    item.warnings.append("Не удалось распарсить JSON-ответ LLM-судьи.")
            except LLMClientError as exc:
                item.warnings.append(f"Ошибка LLM-судьи: {exc}")

        results.append(item)

    return results


def build_markdown_report(
    retrieval_metrics: list[RetrievalModeMetrics],
    gen_results: list[CaseGenerationResult],
) -> str:
    lines: list[str] = ["# RAG Evaluation Report", ""]

    if retrieval_metrics:
        lines.extend(
            [
                "## 1. Retrieval Benchmark (Local, Zero API Cost)",
                "",
                "| Режим поиска | Кейсов | Context Recall@5 | MRR@5 | Refusal | p50 / p95 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in retrieval_metrics:
            ref_str = f"{m.refusal_accuracy:.1%}" if m.refusal_accuracy is not None else "—"
            lat_str = f"{m.p50_ms:.0f} / {m.p95_ms:.0f}" if m.p50_ms is not None else "—"
            lines.append(
                f"| `{m.mode}` | {m.cases_evaluated} | {m.recall_at_5:.1%} | "
                f"{m.mrr_at_5:.3f} | {ref_str} | {lat_str} |"
            )
        lines.append("")

    if gen_results:
        total = len(gen_results)
        refusal_acc = sum(1 for r in gen_results if r.refusal_correct) / total
        non_refused = [r for r in gen_results if not r.should_refuse and r.error is None]
        citation_val = (
            sum(1 for r in non_refused if r.citations_valid) / len(non_refused)
            if non_refused
            else 1.0
        )

        ttft_vals = [r.ttft_ms for r in gen_results if r.ttft_ms is not None]
        total_vals = [r.total_ms for r in gen_results if r.total_ms > 0]
        tokens_sum = sum(r.total_tokens for r in gen_results)

        faith_vals = [r.faithfulness for r in gen_results if r.faithfulness is not None]
        rel_vals = [r.answer_relevance for r in gen_results if r.answer_relevance is not None]

        ttft_str = f"{_percentile(ttft_vals, 50) or '-'} / {_percentile(ttft_vals, 95) or '-'} мс"
        tot_str = f"{_percentile(total_vals, 50) or '-'} / {_percentile(total_vals, 95) or '-'} мс"

        lines.extend(
            [
                "## 2. End-to-End Generation & Quality",
                "",
                "| Метрика | Значение |",
                "| :--- | :--- |",
                f"| Проверено кейсов | {total} |",
                f"| Refusal Accuracy | {refusal_acc:.2%} |",
                f"| Citation Validity | {citation_val:.2%} |",
                f"| TTFT p50 / p95 | {ttft_str} |",
                f"| Total Latency p50 / p95 | {tot_str} |",
                f"| Расход токенов (суммарно) | {tokens_sum} |",
            ]
        )
        if faith_vals:
            avg_f = sum(faith_vals) / len(faith_vals)
            lines.append(f"| LLM-Judge Faithfulness (avg) | {avg_f:.4f} |")
        if rel_vals:
            avg_r = sum(rel_vals) / len(rel_vals)
            lines.append(f"| LLM-Judge Answer Relevance (avg) | {avg_r:.4f} |")
        lines.append("")

        failures = [
            r for r in gen_results if not r.refusal_correct or not r.citations_valid or r.error
        ]
        if failures:
            lines.extend(["## 3. Проблемные кейсы", ""])
            for f in failures:
                lines.append(
                    f"- **`{f.case_id}`** (`{f.category}`): "
                    f"expected_refuse={f.should_refuse}, actual_refuse={f.refused}, "
                    f"citations_valid={f.citations_valid}, error={f.error or 'none'}"
                )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def _list_sample_files() -> list[Path]:
    sample_dir = Path("data/sample_docs")
    if not sample_dir.exists():
        return []
    return [
        p
        for p in sorted(sample_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
    ]


def _write_report_sync(report_path: Path, report_md: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")


async def build_eval_runtime(settings: Settings) -> EvalRuntime:
    """Build real eval runtime backed by ./data/storage/eval_* and sample_docs."""
    eval_settings = Settings(
        _env_file=".env",
        qdrant_path=Path("./data/storage/eval_qdrant"),
        bm25_path=Path("./data/storage/eval_bm25.pkl"),
        registry_path=Path("./data/storage/eval_registry.json"),
        rerank_min_score=settings.rerank_min_score,
    )
    services = build_services(settings=eval_settings)
    for path in await asyncio.to_thread(_list_sample_files):
        await services.ingestion.ingest(str(path))

    return EvalRuntime(
        vector_searcher=services.vector_store,
        bm25_searcher=services.bm25_index,
        retriever=services.retriever,
        settings=eval_settings,
        rag_pipeline=services.rag,
        llm_client=services.llm_client,
    )


async def run_cli(args: argparse.Namespace) -> int:
    settings = get_settings()
    cases = load_dataset(Path(args.dataset))
    runtime = await build_eval_runtime(settings)

    try:
        retrieval_metrics = await evaluate_retrieval_modes(cases, runtime)

        gen_results: list[CaseGenerationResult] = []
        if args.with_generation or args.with_judge:
            gen_results = await evaluate_generation(
                cases,
                runtime,
                settings,
                with_judge=args.with_judge,
                rpm_delay_sec=args.rpm_delay,
            )

        report_md = build_markdown_report(retrieval_metrics, gen_results)
        report_path = Path(args.report)
        await asyncio.to_thread(_write_report_sync, report_path, report_md)
        print(report_md)

        if args.min_recall is not None and retrieval_metrics:
            best_mode = next(
                (m for m in retrieval_metrics if m.mode == "hybrid_rerank"),
                retrieval_metrics[-1],
            )
            if best_mode.recall_at_5 < args.min_recall:
                print(
                    f"[CI GATE FAILED] Context Recall@5 ({best_mode.recall_at_5:.2%}) "
                    f"< порога ({args.min_recall:.2%})",
                    file=sys.stderr,
                )
                return 1
        return 0
    finally:
        if runtime.llm_client is not None:
            close_fn = getattr(runtime.llm_client, "close", None)
            if callable(close_fn):
                await close_fn()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid RAG Evaluation Runner")
    parser.add_argument(
        "--dataset", default="eval/golden_dataset.json", help="Путь к Golden Dataset."
    )
    parser.add_argument("--report", default="eval/report.md", help="Путь для отчёта.")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Запустить сквозную генерацию (Refusal Accuracy, Citation Validity, Latency).",
    )
    parser.add_argument(
        "--with-judge",
        action="store_true",
        help="Включить LLM-as-a-Judge (Faithfulness и Answer Relevance).",
    )
    parser.add_argument(
        "--rpm-delay",
        type=float,
        default=2.2,
        help="Пауза в секундах между вызовами API (защита лимита 30 RPM).",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Порог Context Recall@5 для CI gate (например, 0.85).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_cli(parse_args())))
