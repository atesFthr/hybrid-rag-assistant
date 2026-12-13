"""Thread-safe incremental ingestion pipeline with Protocol interfaces and atomic writes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, Protocol

from src.config import Settings
from src.ingestion.chunker import RawSection, StructureAwareChunker
from src.ingestion.loaders import (
    UnifiedDocumentLoader,
    load_markdown,
    load_pdf,
    load_txt,
)
from src.schemas import DocumentChunk, IngestResponse


class VectorIndexWriter(Protocol):
    """Contract for vector storage supporting incremental doc_id updates."""

    def delete_by_doc_id(self, doc_id: str) -> None: ...

    def upsert_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]] | None = None
    ) -> int: ...


class BM25IndexWriter(Protocol):
    """Contract for lexical BM25 index with atomic disk persistence."""

    def remove_by_doc_id(self, doc_id: str) -> int: ...

    def add_chunks(self, chunks: list[DocumentChunk], auto_save: bool = False) -> int: ...

    def save_atomic(self, target_path: Path | None = None) -> None: ...


class EmbeddingEncoder(Protocol):
    """Contract for local passage embedding encoder."""

    def encode_passages(self, texts: list[str]) -> list[list[float]]: ...


class DocumentLoader(Protocol):
    """Contract for unified document loading."""

    def load(
        self,
        source: str,
        *,
        doc_id: str | None = None,
        version: str | None = None,
        is_active: bool | None = None,
    ) -> tuple[str, list[RawSection]]: ...


class IngestionPipeline:
    """Async-safe incremental upsert pipeline (doc_id + SHA-256) with atomic registry."""

    def __init__(
        self,
        settings: Settings,
        *,
        vector_store: VectorIndexWriter,
        bm25_index: BM25IndexWriter,
        encoder: EmbeddingEncoder,
        chunker: StructureAwareChunker | None = None,
        loader: DocumentLoader | None = None,
    ) -> None:
        self._settings = settings
        self._loader = loader or UnifiedDocumentLoader(
            max_url_bytes=settings.max_url_download_mb * 1024 * 1024
        )
        tokens = max(64, int(settings.chunk_size / 3.5))
        overlap_tokens = min(max(0, int(settings.chunk_overlap / 3.5)), tokens // 2 - 1)
        self._chunker = chunker or StructureAwareChunker(
            chunk_size_tokens=tokens,
            overlap_tokens=overlap_tokens,
        )
        self._encoder = encoder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._lock = asyncio.Lock()

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        path = self._settings.registry_path
        if not path.exists():
            return {}
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def _save_registry_atomic(self, registry: dict[str, dict[str, Any]]) -> None:
        target = self._settings.registry_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(f"{target.suffix}.tmp")
        payload = json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, target)

    @staticmethod
    def compute_sha256(raw_bytes: bytes) -> str:
        return hashlib.sha256(raw_bytes).hexdigest()

    def _upsert_sections_sync(
        self,
        source_label: str,
        canonical_doc_id: str,
        content_hash: str,
        sections: list[RawSection],
    ) -> IngestResponse:
        registry = self._load_registry()
        prev_entry = registry.get(canonical_doc_id)

        if prev_entry and prev_entry.get("content_hash") == content_hash:
            return IngestResponse(
                source=source_label,
                doc_id=canonical_doc_id,
                content_hash=content_hash,
                status="unchanged",
                chunks_added=0,
                message=f"Документ '{canonical_doc_id}' не изменился (SHA-256 совпадает).",
            )

        if not sections:
            raise ValueError(f"Документ {source_label} не содержит извлекаемого текста.")

        is_update = prev_entry is not None
        if is_update:
            self._vector_store.delete_by_doc_id(canonical_doc_id)
            self._bm25_index.remove_by_doc_id(canonical_doc_id)

        normalized_sections = [
            RawSection(
                text=sec.text,
                doc_id=canonical_doc_id,
                source=sec.source,
                doc_type=sec.doc_type,
                content_hash=content_hash,
                page=sec.page,
                section_path=sec.section_path,
                version=sec.version,
                is_active=sec.is_active,
                extra_metadata=sec.extra_metadata,
            )
            for sec in sections
        ]

        chunks = self._chunker.chunk_sections(normalized_sections)
        if not chunks:
            raise ValueError(f"Документ {source_label} не содержит извлекаемых чанков.")

        embeddings = self._encoder.encode_passages([c.text for c in chunks])
        if len(embeddings) != len(chunks):
            raise RuntimeError("Количество эмбеддингов не совпадает с количеством чанков.")

        self._vector_store.upsert_chunks(chunks, embeddings=embeddings)
        self._bm25_index.add_chunks(chunks, auto_save=False)
        self._bm25_index.save_atomic(self._settings.bm25_path)

        registry[canonical_doc_id] = {
            "doc_id": canonical_doc_id,
            "source": source_label,
            "content_hash": content_hash,
            "version": normalized_sections[0].version,
            "is_active": normalized_sections[0].is_active,
            "chunks_count": len(chunks),
        }
        self._save_registry_atomic(registry)

        status: Literal["indexed", "updated"] = "updated" if is_update else "indexed"
        action_word = "обновлён" if is_update else "проиндексирован"
        return IngestResponse(
            source=source_label,
            doc_id=canonical_doc_id,
            content_hash=content_hash,
            status=status,
            chunks_added=len(chunks),
            message=f"Документ '{canonical_doc_id}' {action_word}: {len(chunks)} чанков.",
        )

    async def ingest(
        self,
        source: str,
        *,
        doc_id: str | None = None,
        version: str | None = None,
        is_active: bool | None = None,
    ) -> IngestResponse:
        """Idempotently ingest or update a file path or public URL."""
        async with self._lock:
            content_hash, sections = await asyncio.to_thread(
                self._loader.load,
                source,
                doc_id=doc_id,
                version=version,
                is_active=is_active,
            )
            canonical_id = (
                doc_id
                or (sections[0].doc_id if sections else None)
                or hashlib.sha256(source.encode()).hexdigest()[:16]
            )
            label = sections[0].source if sections else source
            return await asyncio.to_thread(
                self._upsert_sections_sync,
                label,
                canonical_id,
                content_hash,
                sections,
            )

    async def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        doc_id: str | None = None,
        version: str | None = None,
        is_active: bool | None = None,
    ) -> IngestResponse:
        """Idempotently ingest or update uploaded file bytes."""
        async with self._lock:

            def _parse_and_upsert() -> IngestResponse:
                suffix = Path(filename).suffix.lower()
                if suffix == ".pdf":
                    resolved_id, content_hash, sections = load_pdf(
                        raw_bytes,
                        source_name=filename,
                        doc_id_override=doc_id,
                        version=version or "1.0",
                        is_active=True if is_active is None else is_active,
                    )
                elif suffix in {".md", ".markdown"}:
                    resolved_id, content_hash, sections = load_markdown(
                        raw_bytes.decode("utf-8", errors="replace"),
                        source_name=filename,
                        doc_id_override=doc_id,
                        version_override=version,
                        is_active_override=is_active,
                    )
                elif suffix == ".txt":
                    resolved_id, content_hash, sections = load_txt(
                        raw_bytes.decode("utf-8", errors="replace"),
                        source_name=filename,
                        doc_id_override=doc_id,
                        version=version or "1.0",
                        is_active=True if is_active is None else is_active,
                    )
                else:
                    raise ValueError(f"Неподдерживаемый формат файла: {suffix}")

                return self._upsert_sections_sync(filename, resolved_id, content_hash, sections)

            return await asyncio.to_thread(_parse_and_upsert)

    def documents_count(self) -> int:
        """Return total number of registered documents."""
        return len(self._load_registry())

    def active_documents_count(self) -> int:
        """Return count of active documents in registry."""
        return sum(1 for entry in self._load_registry().values() if entry.get("is_active", True))
