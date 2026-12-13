"""Hybrid retrieval: parallel Vector + BM25 -> RRF -> Cross-Encoder Rerank."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Protocol

from src.retrieval.reranker import RerankerProtocol, rerank_candidates
from src.schemas import DocumentChunk, RetrievedChunk

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]
RawSearchHit = RetrievedChunk | tuple[DocumentChunk, float]


class VectorSearcher(Protocol):
    """Контракт векторного поиска (Qdrant + локальные эмбеддинги)."""

    def search(
        self,
        query: str,
        top_k: int = 20,
        only_active: bool = True,
    ) -> list[RawSearchHit]: ...


class BM25Searcher(Protocol):
    """Контракт лексического поиска BM25."""

    def search(
        self,
        query: str,
        top_k: int = 20,
        only_active: bool = True,
    ) -> list[RawSearchHit]: ...


def _to_pairs(
    hits: list[RawSearchHit],
    *,
    is_vector: bool,
) -> list[tuple[DocumentChunk, float]]:
    pairs: list[tuple[DocumentChunk, float]] = []
    for h in hits:
        if isinstance(h, tuple):
            pairs.append((h[0], float(h[1])))
        else:
            score = h.vector_score if is_vector else h.bm25_score
            pairs.append((h.chunk, float(score or 0.0)))
    return pairs


def rrf_fuse(
    vector_results: list[tuple[DocumentChunk, float]],
    bm25_results: list[tuple[DocumentChunk, float]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Объединяет ранжирования Dense-поиска и BM25 через Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(vector_results, start=1):
        rrf_contrib = 1.0 / (k + rank)
        existing = merged.get(chunk.chunk_id)
        if existing is None:
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                vector_score=round(float(score), 6),
                bm25_score=None,
                rrf_score=rrf_contrib,
                rerank_score=0.0,
            )
        else:
            existing.vector_score = round(float(score), 6)
            existing.rrf_score += rrf_contrib

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        rrf_contrib = 1.0 / (k + rank)
        existing = merged.get(chunk.chunk_id)
        if existing is None:
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                vector_score=None,
                bm25_score=round(float(score), 6),
                rrf_score=rrf_contrib,
                rerank_score=0.0,
            )
        else:
            existing.bm25_score = round(float(score), 6)
            existing.rrf_score += rrf_contrib

    ranked = sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)
    for item in ranked:
        item.rrf_score = round(item.rrf_score, 6)

    return ranked[:top_k]


def reciprocal_rank_fusion(
    vector_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Compatibility wrapper accepting RetrievedChunk lists."""
    return rrf_fuse(
        _to_pairs(vector_hits, is_vector=True),
        _to_pairs(bm25_hits, is_vector=False),
        k=rrf_k,
        top_k=top_k,
    )


class HybridRetriever:
    """Гибридный ретривер: параллельный Vector + BM25 -> RRF -> Cross-Encoder Rerank."""

    def __init__(
        self,
        vector_store: VectorSearcher,
        bm25_index: BM25Searcher,
        reranker: RerankerProtocol | None = None,
        retrieval_top_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.retrieval_top_k = retrieval_top_k
        self._rrf_k = rrf_k

    async def retrieve_and_rerank(
        self,
        query: str,
        *,
        only_active: bool = True,
        top_k_candidates: int | None = None,
        top_k_final: int = 5,
    ) -> list[RetrievedChunk]:
        """Асинхронно выполняет гибридный поиск и финальное переранжирование."""
        clean_query = query.strip()
        if not clean_query:
            return []

        k_cand = top_k_candidates or self.retrieval_top_k
        vec_raw, bm25_raw = await asyncio.gather(
            asyncio.to_thread(
                self.vector_store.search,
                clean_query,
                top_k=k_cand,
                only_active=only_active,
            ),
            asyncio.to_thread(
                self.bm25_index.search,
                clean_query,
                top_k=k_cand,
                only_active=only_active,
            ),
        )

        candidates = rrf_fuse(
            _to_pairs(vec_raw, is_vector=True),
            _to_pairs(bm25_raw, is_vector=False),
            k=self._rrf_k,
            top_k=k_cand,
        )
        if not candidates:
            return []
        if self.reranker is None:
            return candidates[:top_k_final]

        texts = [item.chunk.text for item in candidates]
        rerank_scores = await asyncio.to_thread(self.reranker.score_pairs, clean_query, texts)
        if len(rerank_scores) != len(candidates):
            raise RuntimeError("Количество оценок реранкера не совпадает с числом кандидатов.")

        for item, score in zip(candidates, rerank_scores, strict=True):
            item.rerank_score = round(float(score), 6)

        candidates.sort(key=lambda item: item.rerank_score, reverse=True)
        return candidates[:top_k_final]

    def retrieve(
        self,
        query: str,
        top_n: int = 5,
        only_active: bool = True,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> list[RetrievedChunk]:
        """Synchronous retrieval supporting ablation modes for CLI/eval benchmarks."""
        clean_query = query.strip()
        if not clean_query:
            return []

        if mode == "vector":
            raw_hits = self.vector_store.search(
                query=clean_query,
                top_k=top_n,
                only_active=only_active,
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    vector_score=score,
                    rerank_score=score,
                )
                for chunk, score in _to_pairs(raw_hits, is_vector=True)
            ]

        with ThreadPoolExecutor(max_workers=2) as pool:
            vec_future = pool.submit(
                self.vector_store.search,
                query=clean_query,
                top_k=self.retrieval_top_k,
                only_active=only_active,
            )
            bm25_future = pool.submit(
                self.bm25_index.search,
                query=clean_query,
                top_k=self.retrieval_top_k,
                only_active=only_active,
            )
            vec_raw = vec_future.result()
            bm25_raw = bm25_future.result()

        fused = rrf_fuse(
            _to_pairs(vec_raw, is_vector=True),
            _to_pairs(bm25_raw, is_vector=False),
            k=self._rrf_k,
            top_k=self.retrieval_top_k,
        )

        if mode == "hybrid" or self.reranker is None:
            return fused[:top_n]

        return rerank_candidates(
            query=clean_query,
            candidates=fused,
            reranker=self.reranker,
            top_n=top_n,
        )
