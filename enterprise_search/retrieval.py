from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol

from enterprise_search.embeddings import Embedder
from enterprise_search.models import RetrievalResult, SearchHit
from enterprise_search.rerank import Reranker
from enterprise_search.sparse import BM25SparseEncoder, SparseVector


class HybridStore(Protocol):
    def search_dense(
        self, vector: Sequence[float], limit: int, source_types: Sequence[str] | None = None
    ) -> list[SearchHit]: ...

    def search_sparse(
        self, vector: SparseVector, limit: int, source_types: Sequence[str] | None = None
    ) -> list[SearchHit]: ...


def reciprocal_rank_fusion(
    dense: Sequence[SearchHit],
    sparse: Sequence[SearchHit],
    limit: int,
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[SearchHit]:
    scores: defaultdict[str, float] = defaultdict(float)
    hits: dict[str, SearchHit] = {}
    dense_scores: dict[str, float] = {}
    sparse_scores: dict[str, float] = {}
    for rank, hit in enumerate(dense, 1):
        point_id = hit.chunk.point_id
        scores[point_id] += dense_weight / (k + rank)
        hits[point_id] = hit
        dense_scores[point_id] = hit.score
    for rank, hit in enumerate(sparse, 1):
        point_id = hit.chunk.point_id
        scores[point_id] += sparse_weight / (k + rank)
        hits[point_id] = hit
        sparse_scores[point_id] = hit.score
    ordered = sorted(scores, key=lambda point_id: (-scores[point_id], point_id))[:limit]
    return [
        SearchHit(
            chunk=hits[point_id].chunk,
            score=scores[point_id],
            dense_score=dense_scores.get(point_id),
            sparse_score=sparse_scores.get(point_id),
        )
        for point_id in ordered
    ]


def diversify_by_document(
    hits: Sequence[SearchHit], max_per_document: int
) -> list[SearchHit]:
    counts: defaultdict[str, int] = defaultdict(int)
    output: list[SearchHit] = []
    for hit in hits:
        if counts[hit.chunk.doc_id] >= max_per_document:
            continue
        counts[hit.chunk.doc_id] += 1
        output.append(hit)
    return output


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        sparse_encoder: BM25SparseEncoder,
        store: HybridStore,
        reranker: Reranker,
        dense_candidates: int = 60,
        sparse_candidates: int = 60,
        fused_candidates: int = 40,
        top_n: int = 12,
        max_chunks_per_document: int = 3,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder
        self.store = store
        self.reranker = reranker
        self.dense_candidates = dense_candidates
        self.sparse_candidates = sparse_candidates
        self.fused_candidates = fused_candidates
        self.top_n = top_n
        self.max_chunks_per_document = max_chunks_per_document
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self, query: str, source_types: Sequence[str] | None = None
    ) -> RetrievalResult:
        started = time.perf_counter()
        dense_vector = self.embedder.embed_query(query)
        sparse_vector = self.sparse_encoder.encode_query(query)
        embedded = time.perf_counter()
        dense_hits = self.store.search_dense(
            dense_vector, self.dense_candidates, source_types
        )
        sparse_hits = self.store.search_sparse(
            sparse_vector, self.sparse_candidates, source_types
        )
        searched = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            self.fused_candidates,
            self.rrf_k,
            self.dense_weight,
            self.sparse_weight,
        )
        diversified = diversify_by_document(fused, self.max_chunks_per_document)
        reranked = self.reranker.rerank(query, diversified, self.top_n)
        finished = time.perf_counter()
        return RetrievalResult(
            hits=reranked,
            timings_ms={
                "embedding": (embedded - started) * 1000,
                "qdrant_search": (searched - embedded) * 1000,
                "rerank": (finished - searched) * 1000,
                "retrieval_total": (finished - started) * 1000,
            },
        )
