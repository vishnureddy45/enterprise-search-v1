from __future__ import annotations

import atexit
from functools import lru_cache

from enterprise_search.config import Settings, get_settings
from enterprise_search.embeddings import FastEmbedEmbedder
from enterprise_search.generation import OpenAICompatibleGenerator
from enterprise_search.pipeline import SearchPipeline
from enterprise_search.rerank import FastEmbedReranker
from enterprise_search.retrieval import HybridRetriever
from enterprise_search.sparse import BM25SparseEncoder
from enterprise_search.vector_store import QdrantHybridStore


def missing_requirements(settings: Settings) -> list[str]:
    """Local, open-source path needs no API keys, only the BM25 statistics.

    Dense embeddings and reranking run locally via fastembed; generation runs
    on a local Ollama server. Qdrant readiness is checked separately.
    """
    missing = []
    if not settings.sparse_stats_path.exists():
        missing.append(str(settings.sparse_stats_path))
    return missing


@lru_cache(maxsize=1)
def get_store() -> QdrantHybridStore:
    settings = get_settings()
    store = QdrantHybridStore(
        url=settings.qdrant_url,
        api_key=(
            settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None
        ),
        collection=settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
        path=settings.qdrant_path,
    )
    # Close embedded on-disk Qdrant cleanly to avoid a noisy shutdown traceback.
    atexit.register(store.close)
    return store


@lru_cache(maxsize=1)
def get_pipeline() -> SearchPipeline:
    settings = get_settings()
    missing = missing_requirements(settings)
    if missing:
        raise RuntimeError("Missing runtime requirements: " + ", ".join(missing))

    # Free, local components by default. Swap in OpenAIEmbedder / CohereReranker
    # and point the generator at the OpenAI API to use the paid stack instead.
    embedder = FastEmbedEmbedder(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        cache_path=settings.embedding_cache_path,
    )
    sparse_encoder = BM25SparseEncoder.load(settings.sparse_stats_path)
    store = get_store()
    reranker = FastEmbedReranker(model=settings.rerank_model)
    retriever = HybridRetriever(
        embedder=embedder,
        sparse_encoder=sparse_encoder,
        store=store,
        reranker=reranker,
        dense_candidates=settings.dense_candidates,
        sparse_candidates=settings.sparse_candidates,
        fused_candidates=settings.fused_candidates,
        top_n=settings.rerank_top_n,
        max_chunks_per_document=settings.max_chunks_per_document,
        rrf_k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        sparse_weight=settings.sparse_weight,
    )
    generator = OpenAICompatibleGenerator(
        model=settings.generation_model,
        base_url=settings.generation_base_url,
        api_key=settings.generation_api_key,
        num_ctx=settings.generation_num_ctx,
        max_tokens=settings.generation_max_tokens,
        show_progress=settings.generation_stream,
    )
    return SearchPipeline(
        retriever,
        generator,
        settings.answer_context_chunks,
        settings.context_score_gap,
        settings.relevance_floor,
    )
