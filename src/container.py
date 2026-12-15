"""Dependency wiring for FastAPI, CLI scripts, and evaluation."""

from dataclasses import dataclass, field

from src.config import Settings, get_settings
from src.generation.llm_client import AsyncLLMClient, LLMClientProtocol
from src.generation.rag_graph import RAGService
from src.ingestion.pipeline import IngestionPipeline
from src.langfuse_tracer import LangfuseTracer
from src.refunds import RefundService
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import FastEmbedReranker, RerankerProtocol
from src.retrieval.vector_store import EmbedderProtocol, FastEmbedWrapper, QdrantVectorStore


@dataclass
class AppServices:
    """Container holding initialized backend components."""

    settings: Settings
    vector_store: QdrantVectorStore
    bm25_index: BM25Index
    retriever: HybridRetriever
    ingestion: IngestionPipeline
    rag: RAGService
    llm_client: LLMClientProtocol
    refunds: RefundService
    langfuse_tracer: LangfuseTracer
    available_models: list[str] = field(default_factory=list)


def build_services(
    settings: Settings | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    llm_client: LLMClientProtocol | None = None,
    in_memory_qdrant: bool = False,
) -> AppServices:
    """Assemble all application services with optional test overrides."""
    cfg = settings or get_settings()
    emb = embedder or FastEmbedWrapper(cfg.embedding_model)
    rrk = reranker or FastEmbedReranker(cfg.reranker_model)
    llm = llm_client or AsyncLLMClient(cfg)

    vs = QdrantVectorStore(
        path=None if in_memory_qdrant else cfg.qdrant_path,
        collection_name=cfg.qdrant_collection,
        embedder=emb,
    )
    bm25 = BM25Index(index_path=None if in_memory_qdrant else cfg.bm25_path)
    retriever = HybridRetriever(
        vector_store=vs,
        bm25_index=bm25,
        reranker=rrk,
        retrieval_top_k=cfg.retrieval_top_k,
    )
    ingestion = IngestionPipeline(
        settings=cfg,
        vector_store=vs,
        bm25_index=bm25,
        encoder=emb,
    )
    tracer = LangfuseTracer(cfg)
    rag = RAGService(settings=cfg, retriever=retriever, llm_client=llm, langfuse_tracer=tracer)
    refunds = RefundService(storage_path=cfg.refunds_path)

    return AppServices(
        settings=cfg,
        vector_store=vs,
        bm25_index=bm25,
        retriever=retriever,
        ingestion=ingestion,
        rag=rag,
        llm_client=llm,
        refunds=refunds,
        langfuse_tracer=tracer,
    )
