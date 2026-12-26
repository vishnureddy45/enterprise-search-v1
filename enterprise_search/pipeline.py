from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

from enterprise_search.generation import render_answer
from enterprise_search.models import AskResponse, GroundedAnswer, SearchHit
from enterprise_search.retrieval import HybridRetriever


class GroundedGenerator(Protocol):
    def generate(self, question: str, hits: Sequence[SearchHit]) -> GroundedAnswer: ...


def select_context(
    hits: Sequence[SearchHit], max_chunks: int, score_gap: float
) -> list[SearchHit]:
    """Keep the top chunks up to the first large rerank-score drop.

    The cross-encoder scores relevant chunks far above irrelevant ones, so
    cutting at the gap keeps genuinely relevant context and stops distractors
    from confusing a small local model. Always keeps at least the top chunk.
    """
    if not hits:
        return []
    ranked = list(hits[:max_chunks])

    def score(hit: SearchHit) -> float:
        return hit.rerank_score if hit.rerank_score is not None else hit.score

    top = score(ranked[0])
    selected = [ranked[0]]
    for hit in ranked[1:]:
        if top - score(hit) <= score_gap:
            selected.append(hit)
        else:
            break
    return selected


class SearchPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: GroundedGenerator,
        context_chunks: int = 8,
        context_score_gap: float = 5.0,
        relevance_floor: float = -8.0,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.context_chunks = context_chunks
        self.context_score_gap = context_score_gap
        self.relevance_floor = relevance_floor

    def _top_score(self, hits: Sequence[SearchHit]) -> float | None:
        if not hits:
            return None
        return hits[0].rerank_score if hits[0].rerank_score is not None else hits[0].score

    def ask(
        self, question: str, source_types: Sequence[str] | None = None
    ) -> AskResponse:
        started = time.perf_counter()
        retrieval = self.retriever.retrieve(question, source_types)
        top_score = self._top_score(retrieval.hits)
        # Relevance gate: when nothing retrieved clears the floor, refuse instead
        # of letting the model answer from world knowledge with a stray citation.
        if top_score is None or top_score < self.relevance_floor:
            finished = time.perf_counter()
            timings = dict(retrieval.timings_ms)
            timings["generation"] = 0.0
            timings["total"] = (finished - started) * 1000
            return AskResponse(
                answer="I could not find enough evidence in the indexed company documents.",
                citations=[],
                retrieved_document_ids=list(
                    dict.fromkeys(hit.chunk.doc_id for hit in retrieval.hits)
                ),
                insufficient_evidence=True,
                latency_ms={key: round(value, 3) for key, value in timings.items()},
            )
        context = select_context(
            retrieval.hits, self.context_chunks, self.context_score_gap
        )
        generation_started = time.perf_counter()
        grounded = self.generator.generate(question, context)
        answer, citations = render_answer(grounded, context)
        finished = time.perf_counter()
        document_ids = list(dict.fromkeys(hit.chunk.doc_id for hit in retrieval.hits))
        timings = dict(retrieval.timings_ms)
        timings["generation"] = (finished - generation_started) * 1000
        timings["total"] = (finished - started) * 1000
        return AskResponse(
            answer=answer,
            citations=citations,
            retrieved_document_ids=document_ids,
            insufficient_evidence=grounded.insufficient_evidence,
            latency_ms={key: round(value, 3) for key, value in timings.items()},
        )
