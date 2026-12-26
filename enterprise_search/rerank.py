from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from enterprise_search.models import SearchHit


class Reranker(Protocol):
    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]: ...


class FastEmbedReranker:
    """Local, free cross-encoder reranking via fastembed (ONNX, CPU).

    Default model Xenova/ms-marco-MiniLM-L-6-v2.
    """

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model)

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        if not hits:
            return []
        scores = list(self.model.rerank(query, [hit.chunk.embedding_text for hit in hits]))
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        reranked: list[SearchHit] = []
        for index in order[: min(top_n, len(hits))]:
            original = hits[index]
            reranked.append(
                SearchHit(
                    chunk=original.chunk,
                    score=float(scores[index]),
                    dense_score=original.dense_score,
                    sparse_score=original.sparse_score,
                    rerank_score=float(scores[index]),
                )
            )
        return reranked


class CohereReranker:
    """Paid alternative (disabled by default). Uses Cohere Rerank 4.0 Pro."""

    def __init__(self, api_key: str, model: str = "rerank-v4.0-pro") -> None:
        import cohere

        self.client = cohere.ClientV2(api_key=api_key)
        self.model = model

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        if not hits:
            return []
        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=[hit.chunk.embedding_text for hit in hits],
            top_n=min(top_n, len(hits)),
        )
        reranked: list[SearchHit] = []
        for result in response.results:
            original = hits[result.index]
            reranked.append(
                SearchHit(
                    chunk=original.chunk,
                    score=float(result.relevance_score),
                    dense_score=original.dense_score,
                    sparse_score=original.sparse_score,
                    rerank_score=float(result.relevance_score),
                )
            )
        return reranked


class IdentityReranker:
    """Useful for tests and ablations; preserves fused ranking order."""

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        return list(hits[:top_n])
