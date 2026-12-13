"""Unit tests for RRF, alphanumeric BM25 tokenization, and HybridRetriever."""

from src.retrieval.bm25_index import BM25Index, tokenize_text
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_store import QdrantVectorStore
from src.schemas import DocumentChunk, RetrievedChunk


class KeywordDummyEmbedder:
    """Simple bag-of-hints embedder for deterministic vector ranking in tests."""

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        keywords = ["возврат", "премиум", "лимит", "ошибка", "qdrant"]
        result: list[list[float]] = []
        for doc in texts:
            lower = doc.lower()
            vec = [1.0 if kw in lower else 0.05 for kw in keywords]
            result.append(vec)
        return result

    def encode_query(self, query: str) -> list[float]:
        return self.encode_passages([query])[0]


class DummyReranker:
    """Scores chunks higher if they mention exact target term."""

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        q_words = set(query.lower().split())
        scores: list[float] = []
        for doc in texts:
            d_words = set(doc.lower().split())
            overlap = len(q_words & d_words)
            scores.append(min(0.95, 0.1 + 0.3 * overlap))
        return scores


def _make_chunk(cid: str, text: str, is_active: bool = True) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id="doc_" + cid[-4:],
        content_hash="hash_" + cid[-4:],
        text=text,
        source="doc.md",
        doc_type="md",
        is_active=is_active,
    )


def test_tokenizer_preserves_alphanumeric_codes() -> None:
    tokens = tokenize_text("Ошибка MOD-884X-rev2, код E-404 и версия v2.0.")
    assert "mod-884x-rev2" in tokens
    assert "e-404" in tokens
    assert "v2.0" in tokens


def test_rrf_boosts_chunk_present_in_both_lists() -> None:
    c1 = _make_chunk("1", "первый")
    c2 = _make_chunk("2", "второй")
    c3 = _make_chunk("3", "третий")

    vec = [RetrievedChunk(chunk=c1, vector_score=0.9), RetrievedChunk(chunk=c2, vector_score=0.8)]
    bm25 = [RetrievedChunk(chunk=c2, bm25_score=5.5), RetrievedChunk(chunk=c3, bm25_score=4.0)]

    fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60, top_k=5)
    assert fused[0].chunk.chunk_id == "2"
    assert fused[0].vector_score == 0.8
    assert fused[0].bm25_score == 5.5


def test_hybrid_retriever_modes_and_reranking() -> None:
    chunks = [
        _make_chunk("00000000-0000-0000-0000-000000000001", "Возврат для тарифа Премиум 30 дней"),
        _make_chunk("00000000-0000-0000-0000-000000000002", "Ошибка ERR-402-REFUND требует тикет"),
        _make_chunk(
            "00000000-0000-0000-0000-000000000003",
            "Старый регламент возврата",
            is_active=False,
        ),
    ]
    vs = QdrantVectorStore(path=None, collection_name="test_ret", embedder=KeywordDummyEmbedder())
    vs.upsert_chunks(chunks)
    bm25 = BM25Index(index_path=None)
    bm25.add_chunks(chunks)

    retriever = HybridRetriever(
        vector_store=vs,
        bm25_index=bm25,
        reranker=DummyReranker(),
        retrieval_top_k=10,
    )

    hits = retriever.retrieve(
        "Ошибка ERR-402-REFUND", top_n=2, only_active=True, mode="hybrid_rerank"
    )
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "00000000-0000-0000-0000-000000000002"
    assert all(h.chunk.is_active for h in hits)


async def test_async_retrieve_and_rerank() -> None:
    chunks = [
        _make_chunk("00000000-0000-0000-0000-000000000001", "Возврат для тарифа Премиум 30 дней"),
        _make_chunk("00000000-0000-0000-0000-000000000002", "Ошибка ERR-402-REFUND требует тикет"),
    ]
    emb = KeywordDummyEmbedder()
    vs = QdrantVectorStore(path=None, collection_name="test_async_ret", embedder=emb)
    vs.upsert_chunks(chunks)
    bm25 = BM25Index(index_path=None)
    bm25.add_chunks(chunks)

    retriever = HybridRetriever(vector_store=vs, bm25_index=bm25, reranker=DummyReranker())
    hits = await retriever.retrieve_and_rerank("Ошибка ERR-402-REFUND", top_k_final=2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "00000000-0000-0000-0000-000000000002"
