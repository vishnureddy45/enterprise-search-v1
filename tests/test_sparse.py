from __future__ import annotations

from pathlib import Path

from enterprise_search.sparse import BM25SparseEncoder


def test_fit_and_encode_rare_term_scores_higher():
    corpus = [
        "the quick brown fox",
        "the lazy dog sleeps",
        "the quick cat runs",
        "SUP-41652 prefix lookup fallback",
    ]
    encoder = BM25SparseEncoder()
    encoder.fit(corpus)
    vector = encoder.encode_document("SUP-41652 the")
    weights = dict(zip(vector.indices, vector.values, strict=True))
    rare = encoder.feature_id("sup-41652")
    common = encoder.feature_id("the")
    assert weights[rare] > weights[common]


def test_save_and_load_roundtrip(tmp_path: Path):
    encoder = BM25SparseEncoder()
    encoder.fit(["alpha beta gamma", "beta gamma delta"])
    path = tmp_path / "stats.json"
    encoder.save(path)
    loaded = BM25SparseEncoder.load(path)
    assert loaded.stats is not None
    assert loaded.stats.document_count == 2
    original = encoder.encode_query("beta delta")
    restored = loaded.encode_query("beta delta")
    assert original.indices == restored.indices
    assert original.values == restored.values


def test_query_encoding_is_deterministic():
    encoder = BM25SparseEncoder()
    encoder.fit(["one two three", "two three four"])
    first = encoder.encode_query("two three")
    second = encoder.encode_query("two three")
    assert first.indices == second.indices
    assert first.values == second.values
