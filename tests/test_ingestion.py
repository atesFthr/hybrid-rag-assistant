"""Unit tests for loaders, StructureAwareChunker, SSRF guard, and async upsert pipeline."""

import hashlib
from pathlib import Path

import pytest
from src.config import Settings
from src.ingestion.chunker import StructureAwareChunker, chunk_sections
from src.ingestion.loaders import (
    UnsafeURLError,
    _clean_pdf_page_text,
    load_markdown,
    load_pdf,
    validate_public_url,
)
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.bm25_index import BM25Index
from src.retrieval.vector_store import QdrantVectorStore


class DummyEmbedder:
    """Deterministic lightweight embedder for fast offline tests."""

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for doc in texts:
            digest = hashlib.sha256(doc.encode("utf-8")).digest()
            vec = [b / 255.0 for b in digest[:16]]
            vectors.append(vec)
        return vectors

    def encode_query(self, query: str) -> list[float]:
        return self.encode_passages([query])[0]


def test_markdown_structure_and_table_preservation() -> None:
    md = """---
doc_id: "custom_policy"
version: "2.0"
is_active: true
---
# Главный раздел

Вводный абзац.

## Подраздел таблиц
| Тариф | Срок | Код |
| --- | --- | --- |
| Базовый | 14 дней | REF-BASE |
| Премиум | 30 дней | REF-PREM |
"""
    doc_id, content_hash, sections = load_markdown(md, source_name="test.md")
    assert doc_id == "custom_policy"
    assert len(content_hash) == 64
    assert len(sections) == 2

    chunks = chunk_sections(sections, content_hash=content_hash, chunk_size=1200, chunk_overlap=100)
    assert len(chunks) == 2
    assert "Раздел: Главный раздел > Подраздел таблиц" in chunks[1].text
    assert "| Базовый | 14 дней | REF-BASE |" in chunks[1].text
    assert "| Премиум | 30 дней | REF-PREM |" in chunks[1].text


def test_large_markdown_table_splits_keeping_header_in_every_chunk() -> None:
    rows = "\n".join(
        f"| Тариф-{i:02d} | Описание условий возврата для категории {i:02d} | CODE-{i:02d} |"
        for i in range(1, 12)
    )
    md = f"# Тарифы\n\n| Тариф | Условия | Код |\n| --- | --- | --- |\n{rows}\n"
    _, _, sections = load_markdown(md, source_name="big_table.md")
    chunker = StructureAwareChunker(chunk_size_tokens=90, overlap_tokens=15)
    chunks = chunker.chunk_sections(sections)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert "| Тариф | Условия | Код |" in chunk.text
        assert "| --- | --- | --- |" in chunk.text


def test_pdf_loader_reads_sample_guide() -> None:
    pdf_path = Path("data/sample_docs/limitdeck_api_guide.pdf")
    assert pdf_path.exists()
    doc_id, content_hash, sections = load_pdf(pdf_path)
    assert doc_id == "limitdeck_api_guide"
    assert len(content_hash) == 64
    assert len(sections) == 4
    assert sections[0].page == 1


def test_ssrf_url_guard_blocks_internal_hosts() -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_url("http://127.0.0.1:8000/admin")
    with pytest.raises(UnsafeURLError):
        validate_public_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(UnsafeURLError):
        validate_public_url("file:///etc/passwd")


def test_pdf_hyphenation_and_markdown_tilde_code_fence() -> None:
    assert _clean_pdf_page_text("програм-\nмирование\n\n\n\nстрока") == "программирование\n\nстрока"

    md = "# Заголовок\n~~~\n# Это комментарий в коде\n~~~\nТекст."
    _, _, sections = load_markdown(md, source_name="code.md")
    assert len(sections) == 1
    assert "# Это комментарий в коде" in sections[0].text


async def test_incremental_upsert_removes_stale_chunks_on_update(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant",
        bm25_path=tmp_path / "bm25.pkl",
        registry_path=tmp_path / "registry.json",
    )
    embedder = DummyEmbedder()
    vs = QdrantVectorStore(path=None, collection_name="test_upsert", embedder=embedder)
    bm25 = BM25Index(index_path=settings.bm25_path)
    pipeline = IngestionPipeline(
        settings=settings,
        vector_store=vs,
        bm25_index=bm25,
        encoder=embedder,
    )

    r1 = await pipeline.ingest_bytes(
        filename="reglament.md",
        raw_bytes=b"# V1\n\nLegacy code LEGACY-999.",
        doc_id="reglament",
        version="1.0",
    )
    assert r1.status == "indexed"
    assert len(bm25.search("LEGACY-999", top_k=5)) == 1

    r_same = await pipeline.ingest_bytes(
        filename="reglament.md",
        raw_bytes=b"# V1\n\nLegacy code LEGACY-999.",
        doc_id="reglament",
        version="1.0",
    )
    assert r_same.status == "unchanged"

    r_upd = await pipeline.ingest_bytes(
        filename="reglament.md",
        raw_bytes=b"# V2\n\nModern code MOD-884X-rev2.",
        doc_id="reglament",
        version="2.0",
    )
    assert r_upd.status == "updated"
    assert len(bm25.search("LEGACY-999", top_k=5)) == 0
    assert len(bm25.search("MOD-884X-rev2", top_k=5)) == 1
    assert vs.count() == 1
    assert bm25.count() == 1
