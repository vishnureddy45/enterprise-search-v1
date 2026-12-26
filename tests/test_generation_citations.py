from __future__ import annotations

import pytest

from enterprise_search.generation import (
    CitationValidationError,
    map_labeled_response,
    render_answer,
    validate_grounded_answer,
)
from enterprise_search.models import Claim, GroundedAnswer


def test_valid_answer_passes(make_hit):
    hits = [make_hit("p1", "d1", 0.9), make_hit("p2", "d2", 0.8)]
    answer = GroundedAnswer(
        claims=[Claim(text="A fact.", citation_ids=["p1"])],
        insufficient_evidence=False,
    )
    validate_grounded_answer(answer, hits)


def test_citation_outside_context_is_rejected(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    answer = GroundedAnswer(
        claims=[Claim(text="A fact.", citation_ids=["p-unknown"])],
        insufficient_evidence=False,
    )
    with pytest.raises(CitationValidationError):
        validate_grounded_answer(answer, hits)


def test_supported_answer_without_claims_is_rejected(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    answer = GroundedAnswer(claims=[], insufficient_evidence=False)
    with pytest.raises(CitationValidationError):
        validate_grounded_answer(answer, hits)


def test_insufficient_evidence_with_claims_is_rejected(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    answer = GroundedAnswer(
        claims=[Claim(text="x", citation_ids=["p1"])],
        insufficient_evidence=True,
    )
    with pytest.raises(CitationValidationError):
        validate_grounded_answer(answer, hits)


def test_render_answer_appends_citation_labels(make_hit):
    hits = [make_hit("p1", "d1", 0.9, text="evidence text")]
    answer = GroundedAnswer(
        claims=[Claim(text="A fact.", citation_ids=["p1"])],
        insufficient_evidence=False,
    )
    text, citations = render_answer(answer, hits)
    assert "d1#chunk-0" in text
    assert len(citations) == 1
    assert citations[0].document_id == "d1"
    assert citations[0].excerpt.startswith("evidence text")


def test_render_insufficient_evidence_has_no_citations(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    answer = GroundedAnswer(claims=[], insufficient_evidence=True)
    text, citations = render_answer(answer, hits)
    assert citations == []
    assert "enough evidence" in text


def test_map_labeled_response_maps_numbers_to_ids(make_hit):
    hits = [make_hit("p1", "d1", 0.9), make_hit("p2", "d2", 0.8)]
    raw = {"claims": [{"text": "A fact.", "sources": [2]}], "insufficient_evidence": False}
    answer = map_labeled_response(raw, hits)
    assert answer.claims[0].citation_ids == ["p2"]


def test_map_labeled_response_accepts_numeric_strings(make_hit):
    hits = [make_hit("p1", "d1", 0.9), make_hit("p2", "d2", 0.8)]
    raw = {"claims": [{"text": "A fact.", "sources": ["1", "2"]}]}
    answer = map_labeled_response(raw, hits)
    assert answer.claims[0].citation_ids == ["p1", "p2"]


def test_map_labeled_response_drops_out_of_range_sources(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    raw = {"claims": [{"text": "A fact.", "sources": [1, 9]}]}
    answer = map_labeled_response(raw, hits)
    assert answer.claims[0].citation_ids == ["p1"]


def test_map_labeled_response_honors_insufficient(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    answer = map_labeled_response({"claims": [], "insufficient_evidence": True}, hits)
    assert answer.insufficient_evidence is True
    assert answer.claims == []


def test_map_labeled_response_raises_on_unusable_output(make_hit):
    hits = [make_hit("p1", "d1", 0.9)]
    with pytest.raises(ValueError):
        map_labeled_response({"claims": [{"text": "x", "sources": [99]}]}, hits)
