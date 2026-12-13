"""Thread-safe local Cross-Encoder reranker using FastEmbed ONNX runtime."""

from __future__ import annotations

import math
import threading
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.schemas import RetrievedChunk


def _sigmoid(logit: float) -> float:
    clamped = max(-50.0, min(50.0, logit))
    return 1.0 / (1.0 + math.exp(-clamped))


class RerankerProtocol(Protocol):
    """Minimal protocol for cross-encoder rerankers."""

    def score_pairs(self, query: str, texts: list[str]) -> list[float]: ...


class LocalCrossEncoderReranker:
    """Thread-safe lazy Cross-Encoder on CPU with sigmoid score normalization."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3-int8") -> None:
        self._model_name = model_name
        self._model: TextCrossEncoder | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Return sigmoid-normalized relevance scores aligned with input texts."""
        if not texts:
            return []
        with self._lock:
            raw_logits = list(self._get_model().rerank(query=query, documents=texts))
        return [_sigmoid(float(val)) for val in raw_logits]

    def score(self, query: str, documents: list[str]) -> list[float]:
        return self.score_pairs(query=query, texts=documents)


FastEmbedReranker = LocalCrossEncoderReranker


def rerank_candidates(
    query: str,
    candidates: list[RetrievedChunk],
    reranker: RerankerProtocol,
    top_n: int = 5,
) -> list[RetrievedChunk]:
    """Score candidate chunks with cross-encoder and return sorted Top-N."""
    if not candidates:
        return []

    scores = reranker.score_pairs(query=query, texts=[c.chunk.text for c in candidates])
    reranked = [
        item.model_copy(update={"rerank_score": round(float(score), 6)})
        for item, score in zip(candidates, scores, strict=True)
    ]
    reranked.sort(key=lambda c: c.rerank_score, reverse=True)
    return reranked[:top_n]
