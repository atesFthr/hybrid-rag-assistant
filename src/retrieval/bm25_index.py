"""Thread-safe lexical BM25 index with atomic disk persistence."""

from __future__ import annotations

import os
import pickle
import re
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.schemas import DocumentChunk

# Preserves alphanumeric codes and versions (MOD-884X-rev2, E-404, HTTP_402, v2.0)
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+(?:[-_.][a-zа-яё0-9]+)*", re.IGNORECASE)


def tokenize_text(text: str) -> list[str]:
    """Normalize text into BM25 tokens preserving error codes and version numbers."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Thread-safe lexical BM25 index implementing BM25IndexWriter and BM25Searcher."""

    def __init__(self, index_path: Path | None = None) -> None:
        self.index_path = index_path
        self._lock = threading.RLock()
        self._chunks: list[DocumentChunk] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

        if index_path is not None and index_path.exists():
            self.load(index_path)

    def _rebuild(self) -> None:
        if not self._corpus_tokens:
            self._bm25 = None
            return
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def remove_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks for doc_id and rebuild index."""
        with self._lock:
            kept_chunks: list[DocumentChunk] = []
            kept_tokens: list[list[str]] = []
            removed = 0
            for chunk, tokens in zip(self._chunks, self._corpus_tokens, strict=True):
                if chunk.doc_id != doc_id:
                    kept_chunks.append(chunk)
                    kept_tokens.append(tokens)
                else:
                    removed += 1
            self._chunks = kept_chunks
            self._corpus_tokens = kept_tokens
            self._rebuild()
            return removed

    def add_chunks(self, chunks: list[DocumentChunk], auto_save: bool = False) -> int:
        """Add or replace chunks by chunk_id and rebuild BM25."""
        if not chunks:
            return 0
        with self._lock:
            existing_ids = {c.chunk_id for c in self._chunks}
            incoming_ids = {c.chunk_id for c in chunks}
            if existing_ids & incoming_ids:
                kept_pairs = [
                    (c, t)
                    for c, t in zip(self._chunks, self._corpus_tokens, strict=True)
                    if c.chunk_id not in incoming_ids
                ]
                self._chunks = [c for c, _ in kept_pairs]
                self._corpus_tokens = [t for _, t in kept_pairs]

            for chunk in chunks:
                self._chunks.append(chunk)
                self._corpus_tokens.append(tokenize_text(chunk.text))
            self._rebuild()
            if auto_save and self.index_path is not None:
                self.save_atomic(self.index_path)
            return len(chunks)

    def save_atomic(self, target_path: Path | None = None) -> None:
        """Atomically persist chunks and tokenized corpus via .tmp + os.replace."""
        path = target_path or self.index_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")

        with self._lock:
            payload = {
                "chunks": [c.model_dump() for c in self._chunks],
                "corpus_tokens": self._corpus_tokens,
            }
            with tmp_path.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, path)

    def load(self, source_path: Path) -> None:
        """Load persisted index from disk (supports dict and legacy list formats)."""
        with self._lock:
            with source_path.open("rb") as fh:
                payload = pickle.load(fh)
            if isinstance(payload, dict):
                raw_chunks = payload.get("chunks", [])
                self._chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
                self._corpus_tokens = payload.get("corpus_tokens") or [
                    tokenize_text(c.text) for c in self._chunks
                ]
            elif isinstance(payload, list):
                self._chunks = [DocumentChunk.model_validate(item) for item in payload]
                self._corpus_tokens = [tokenize_text(c.text) for c in self._chunks]
            self._rebuild()

    def search(
        self,
        query: str,
        top_k: int = 20,
        only_active: bool = True,
    ) -> list[tuple[DocumentChunk, float]]:
        """Lexical BM25 search with is_active filter and small-corpus IDF fallback."""
        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        q_set = set(query_tokens)
        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []
            scores = self._bm25.get_scores(query_tokens)
            small_corpus = len(self._chunks) <= 3

            scored_items: list[tuple[DocumentChunk, float]] = []
            for chunk, doc_tokens, raw_score in zip(
                self._chunks, self._corpus_tokens, scores, strict=True
            ):
                if only_active and not chunk.is_active:
                    continue
                eff_score = float(raw_score)
                if eff_score <= 0.0 and small_corpus:
                    overlap = len(q_set & set(doc_tokens))
                    if overlap > 0:
                        eff_score = overlap / len(q_set)
                if eff_score > 0.0:
                    scored_items.append((chunk, eff_score))

        scored_items.sort(key=lambda pair: pair[1], reverse=True)
        return scored_items[:top_k]

    def count(self) -> int:
        """Return number of chunks in BM25 index."""
        with self._lock:
            return len(self._chunks)
