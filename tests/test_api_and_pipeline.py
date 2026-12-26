from __future__ import annotations

from fastapi.testclient import TestClient

from enterprise_search.api import app
from enterprise_search.models import Claim, GroundedAnswer, RetrievalResult, SearchHit
from enterprise_search.pipeline import SearchPipeline, select_context
from enterprise_search.rerank import IdentityReranker


def test_health_endpoint_needs_no_credentials():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


class _StubRetriever:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query, source_types=None):
        return RetrievalResult(hits=self._hits, timings_ms={"retrieval_total": 1.0})


class _StubGenerator:
    def generate(self, question, hits):
        return GroundedAnswer(
            claims=[Claim(text="A grounded fact.", citation_ids=[hits[0].chunk.point_id])],
            insufficient_evidence=False,
        )


def test_pipeline_builds_cited_response(make_hit):
    hits = [make_hit("p1", "d1", 0.9, text="evidence"), make_hit("p2", "d2", 0.8)]
    pipeline = SearchPipeline(_StubRetriever(hits), _StubGenerator(), context_chunks=8)
    response = pipeline.ask("what happened?")
    assert "d1#chunk-0" in response.answer
    assert response.retrieved_document_ids == ["d1", "d2"]
    assert response.insufficient_evidence is False
    assert "total" in response.latency_ms
    assert len(response.citations) == 1


def test_identity_reranker_truncates(make_hit):
    hits = [make_hit(f"p{i}", f"d{i}", 1.0 - i / 10) for i in range(5)]
    reranked = IdentityReranker().rerank("q", hits, top_n=3)
    assert len(reranked) == 3


def _rescore(hit, rerank_score):
    return SearchHit(chunk=hit.chunk, score=hit.score, rerank_score=rerank_score)


def test_select_context_cuts_at_score_gap(make_hit):
    hits = [
        _rescore(make_hit("p1", "d1", 0.0), 4.1),
        _rescore(make_hit("p2", "d1", 0.0), -0.6),
        _rescore(make_hit("p3", "d2", 0.0), -5.8),
        _rescore(make_hit("p4", "d3", 0.0), -6.0),
    ]
    selected = select_context(hits, max_chunks=8, score_gap=5.0)
    assert [h.chunk.point_id for h in selected] == ["p1", "p2"]


def test_select_context_keeps_top_when_all_drop(make_hit):
    hits = [
        _rescore(make_hit("p1", "d1", 0.0), 2.0),
        _rescore(make_hit("p2", "d2", 0.0), -20.0),
    ]
    selected = select_context(hits, max_chunks=8, score_gap=5.0)
    assert [h.chunk.point_id for h in selected] == ["p1"]


def test_select_context_respects_max_chunks(make_hit):
    hits = [_rescore(make_hit(f"p{i}", "d1", 0.0), 1.0) for i in range(10)]
    selected = select_context(hits, max_chunks=3, score_gap=5.0)
    assert len(selected) == 3


def test_relevance_gate_refuses_when_below_floor(make_hit):
    hits = [_rescore(make_hit("p1", "d1", 0.0), -11.0)]

    class _Retr:
        def retrieve(self, q, source_types=None):
            return RetrievalResult(hits=hits, timings_ms={"retrieval_total": 1.0})

    class _Gen:
        def generate(self, q, h):  # must not be called
            raise AssertionError("generation should be skipped below the floor")

    pipeline = SearchPipeline(_Retr(), _Gen(), context_chunks=5, relevance_floor=-8.0)
    response = pipeline.ask("what is the capital of France?")
    assert response.insufficient_evidence is True
    assert response.citations == []


def test_relevance_gate_allows_weak_but_valid(make_hit):
    hits = [_rescore(make_hit("p1", "d1", 0.0), -4.0)]

    class _Retr:
        def retrieve(self, q, source_types=None):
            return RetrievalResult(hits=hits, timings_ms={"retrieval_total": 1.0})

    pipeline = SearchPipeline(_Retr(), _StubGenerator(), context_chunks=5, relevance_floor=-8.0)
    response = pipeline.ask("a genuine but weakly matching question")
    assert response.insufficient_evidence is False
    assert "d1#chunk-0" in response.answer
