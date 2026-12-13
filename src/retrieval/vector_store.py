"""Thread-safe local Qdrant vector store and FastEmbed CPU encoder."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.schemas import DocumentChunk


class EmbedderProtocol(Protocol):
    """Minimal protocol for text embedding models (easy to mock in tests)."""

    def encode_passages(self, texts: list[str]) -> list[list[float]]: ...

    def encode_query(self, query: str) -> list[float]: ...


class FastEmbedEncoder:
    """Thread-safe lazy FastEmbed CPU encoder using native passage_embed / query_embed."""

    def __init__(
        self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ) -> None:
        self._model_name = model_name
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()
        self._vector_size: int | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    @property
    def vector_size(self) -> int:
        if self._vector_size is None:
            with self._lock:
                sample = next(self._get_model().query_embed(["init"]))
                self._vector_size = len(sample)
        return self._vector_size

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        """Encode document passages (uses FastEmbed native passage_embed)."""
        if not texts:
            return []
        with self._lock:
            vectors = self._get_model().passage_embed(texts)
            return [vec.tolist() for vec in vectors]

    def encode_query(self, query: str) -> list[float]:
        """Encode search query (uses FastEmbed native query_embed)."""
        with self._lock:
            vec = next(self._get_model().query_embed([query]))
            return vec.tolist()

    def embed(self, documents: list[str]) -> list[list[float]]:
        """Alias for encode_passages."""
        return self.encode_passages(documents)


FastEmbedWrapper = FastEmbedEncoder


class QdrantVectorStore:
    """Thread-safe local Qdrant store implementing VectorIndexWriter and VectorSearcher."""

    def __init__(
        self,
        path: Path | str | None = None,
        collection_name: str = "knowledge_base",
        embedder: EmbedderProtocol | None = None,
        *,
        storage_path: Path | None = None,
        encoder: EmbedderProtocol | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        resolved_encoder = encoder or embedder
        if resolved_encoder is None:
            raise ValueError("Необходимо передать encoder или embedder в QdrantVectorStore.")
        self._encoder = resolved_encoder
        self._collection_name = collection_name
        self._lock = threading.RLock()

        target_path = storage_path or path
        if client is not None:
            self._client = client
        elif target_path is None:
            self._client = QdrantClient(location=":memory:")
        else:
            Path(target_path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(target_path))

    def _ensure_collection(self, vector_size: int) -> None:
        with self._lock:
            if not self._client.collection_exists(self._collection_name):
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE,
                    ),
                )

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all points belonging to doc_id before re-indexing updated version."""
        with self._lock:
            if not self._client.collection_exists(self._collection_name):
                return
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id",
                                match=MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]] | None = None,
    ) -> int:
        """Store or update chunks and embeddings in Qdrant."""
        if not chunks:
            return 0
        vectors = (
            embeddings
            if embeddings is not None
            else self._encoder.encode_passages([c.text for c in chunks])
        )
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            self._ensure_collection(len(vectors[0]))
            self._client.upsert(
                collection_name=self._collection_name,
                points=points,
                wait=True,
            )
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 20,
        only_active: bool = True,
    ) -> list[tuple[DocumentChunk, float]]:
        """Semantic search returning (DocumentChunk, cosine_score) pairs."""
        with self._lock:
            if not self._client.collection_exists(self._collection_name):
                return []

        query_vector = self._encoder.encode_query(query)
        query_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="is_active",
                        match=MatchValue(value=True),
                    )
                ]
            )
            if only_active
            else None
        )

        with self._lock:
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

        results: list[tuple[DocumentChunk, float]] = []
        for point in response.points:
            if not point.payload:
                continue
            chunk = DocumentChunk.model_validate(point.payload)
            results.append((chunk, float(point.score)))
        return results

    def count(self) -> int:
        """Return total stored chunks in Qdrant collection."""
        with self._lock:
            if not self._client.collection_exists(self._collection_name):
                return 0
            return int(self._client.count(collection_name=self._collection_name).count)

    def close(self) -> None:
        with self._lock:
            self._client.close()
