from __future__ import annotations

from enterprise_search.evaluation import context_metrics, percentile


def test_context_metrics_partial_overlap():
    metrics = context_metrics(["a", "b"], ["a", "c", "d"])
    assert metrics is not None
    assert metrics["context_recall"] == 0.5
    assert round(metrics["context_precision"], 4) == round(1 / 3, 4)


def test_context_metrics_none_when_no_gold():
    assert context_metrics([], ["a"]) is None


def test_context_metrics_empty_retrieval():
    metrics = context_metrics(["a"], [])
    assert metrics == {"context_recall": 0.0, "context_precision": 0.0}


def test_percentile_interpolates():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 1.0) == 40.0
    assert percentile(values, 0.5) == 25.0
