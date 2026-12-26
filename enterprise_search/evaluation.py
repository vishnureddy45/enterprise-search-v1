from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from enterprise_search.pipeline import SearchPipeline


def context_metrics(expected: list[str], retrieved: list[str]) -> dict[str, float] | None:
    if not expected:
        return None
    expected_set = set(expected)
    retrieved_set = set(retrieved)
    overlap = expected_set & retrieved_set
    return {
        "context_recall": len(overlap) / len(expected_set),
        "context_precision": len(overlap) / len(retrieved_set) if retrieved_set else 0.0,
    }


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def load_questions(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                questions.append(json.loads(line))
                if limit is not None and len(questions) >= limit:
                    break
    return questions


def run_benchmark(
    pipeline: SearchPipeline,
    questions_file: Path,
    answers_path: Path,
    report_path: Path,
    limit: int | None = None,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    """Evaluate the pipeline over the benchmark questions.

    retrieval_only skips answer generation (the slow, LLM-bound step) and scores
    only document recall/precision plus retrieval latency. This finishes in
    seconds because retrieval does not depend on the LLM.
    """
    questions = load_questions(questions_file, limit)
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    metrics: list[dict[str, float]] = []
    latencies: list[float] = []
    by_type: dict[str, list[dict[str, float]]] = {}
    errors = 0
    with answers_path.open("w", encoding="utf-8") as answers:
        for index, question in enumerate(questions, 1):
            try:
                if retrieval_only:
                    retrieval = pipeline.retriever.retrieve(question["question"])
                    document_ids = list(
                        dict.fromkeys(hit.chunk.doc_id for hit in retrieval.hits)
                    )
                    latency_ms = {k: round(v, 3) for k, v in retrieval.timings_ms.items()}
                    total_latency = latency_ms["retrieval_total"]
                    row: dict[str, Any] = {
                        "question_id": question["question_id"],
                        "document_ids": document_ids,
                        "latency_ms": latency_ms,
                    }
                else:
                    response = pipeline.ask(question["question"])
                    document_ids = response.retrieved_document_ids
                    total_latency = response.latency_ms["total"]
                    row = {
                        "question_id": question["question_id"],
                        "answer": response.answer,
                        "document_ids": document_ids,
                        "citations": [item.model_dump() for item in response.citations],
                        "latency_ms": response.latency_ms,
                    }
            except Exception as error:  # keep the run alive; record the failure
                errors += 1
                answers.write(
                    json.dumps(
                        {
                            "question_id": question["question_id"],
                            "answer": "",
                            "document_ids": [],
                            "error": f"{type(error).__name__}: {error}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                print(f"Evaluated {index}/{len(questions)}: {question['question_id']} [ERROR]")
                continue
            answers.write(json.dumps(row, ensure_ascii=False) + "\n")
            metric = context_metrics(
                question.get("expected_doc_ids", []), document_ids
            )
            if metric is not None:
                metrics.append(metric)
                by_type.setdefault(question["question_type"], []).append(metric)
            latencies.append(total_latency)
            print(f"Evaluated {index}/{len(questions)}: {question['question_id']}")

    def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            key: round(statistics.fmean(row[key] for row in rows), 4)
            for key in ("context_recall", "context_precision")
        }

    report = {
        "mode": "retrieval_only" if retrieval_only else "end_to_end",
        "questions": len(questions),
        "errors": errors,
        "retrieval_questions": len(metrics),
        "retrieval": aggregate(metrics),
        "retrieval_by_question_type": {
            key: aggregate(value) for key, value in sorted(by_type.items())
        },
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 3),
            "p95": round(percentile(latencies, 0.95), 3),
            "p99": round(percentile(latencies, 0.99), 3),
        },
        "generation_factuality": {
            "status": "run the benchmark's official metrics_based_eval on answers_path",
            "answers_path": str(answers_path),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
