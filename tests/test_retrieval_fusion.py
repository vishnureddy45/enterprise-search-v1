from __future__ import annotations

from enterprise_search.retrieval import diversify_by_document, reciprocal_rank_fusion


def test_rrf_rewards_agreement_across_both_lists(make_hit):
    dense = [make_hit("p1", "d1", 0.9), make_hit("p2", "d2", 0.8)]
    sparse = [make_hit("p2", "d2", 5.0), make_hit("p3", "d3", 4.0)]
    fused = reciprocal_rank_fusion(dense, sparse, limit=10, k=60)
    # p2 appears in both lists, so it should rank first.
    assert fused[0].chunk.point_id == "p2"
    assert {hit.chunk.point_id for hit in fused} == {"p1", "p2", "p3"}


def test_rrf_preserves_component_scores(make_hit):
    dense = [make_hit("p1", "d1", 0.9)]
    sparse = [make_hit("p1", "d1", 7.0)]
    fused = reciprocal_rank_fusion(dense, sparse, limit=5)
    assert fused[0].dense_score == 0.9
    assert fused[0].sparse_score == 7.0


def test_weighting_can_favor_sparse(make_hit):
    dense = [make_hit("p1", "d1", 0.9)]
    sparse = [make_hit("p2", "d2", 0.9)]
    fused = reciprocal_rank_fusion(
        dense, sparse, limit=5, dense_weight=0.1, sparse_weight=10.0
    )
    assert fused[0].chunk.point_id == "p2"


def test_diversify_caps_chunks_per_document(make_hit):
    hits = [
        make_hit("p1", "d1", 0.9),
        make_hit("p2", "d1", 0.8),
        make_hit("p3", "d1", 0.7),
        make_hit("p4", "d2", 0.6),
    ]
    diversified = diversify_by_document(hits, max_per_document=2)
    doc_ids = [hit.chunk.doc_id for hit in diversified]
    assert doc_ids.count("d1") == 2
    assert "d2" in doc_ids
