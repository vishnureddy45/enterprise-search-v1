from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Annotated

import typer

from enterprise_search.config import get_settings
from enterprise_search.dependencies import get_pipeline
from enterprise_search.evaluation import run_benchmark
from enterprise_search.indexing import (
    fit_sparse_encoder,
    index_benchmark,
    index_corpus,
    inspect_corpus,
)

app = typer.Typer(no_args_is_help=True, help="Citation-first enterprise search tools.")


def _sources(value: list[str] | None) -> list[str] | None:
    return value or None


@app.command("inspect-corpus")
def inspect_corpus_command(
    limit: Annotated[int | None, typer.Option(help="Maximum documents to inspect.")] = None,
    source: Annotated[
        list[str] | None, typer.Option(help="Source type; repeat to select several.")
    ] = None,
) -> None:
    report = inspect_corpus(get_settings(), _sources(source), limit)
    typer.echo(json.dumps(dataclasses.asdict(report), indent=2))


@app.command("fit-sparse")
def fit_sparse_command(
    limit: Annotated[int | None, typer.Option(help="Maximum documents to fit.")] = None,
    source: Annotated[list[str] | None, typer.Option()] = None,
) -> None:
    settings = get_settings()
    encoder = fit_sparse_encoder(settings, _sources(source), limit)
    assert encoder.stats is not None
    typer.echo(
        json.dumps(
            {
                "path": str(settings.sparse_stats_path),
                "chunks": encoder.stats.document_count,
                "average_terms": round(encoder.stats.average_length, 2),
                "features": len(encoder.stats.document_frequencies),
            },
            indent=2,
        )
    )


@app.command("index")
def index_command(
    limit: Annotated[int | None, typer.Option(help="Maximum documents to index.")] = None,
    source: Annotated[list[str] | None, typer.Option()] = None,
    batch_size: Annotated[int, typer.Option(min=1, max=256)] = 64,
    recreate: Annotated[
        bool, typer.Option(help="Delete and recreate the Qdrant collection.")
    ] = False,
) -> None:
    report = index_corpus(
        get_settings(), _sources(source), limit, batch_size, recreate
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("index-benchmark")
def index_benchmark_command(
    question_limit: Annotated[
        int | None, typer.Option(help="Only index gold docs for the first N questions.")
    ] = None,
    distractors: Annotated[
        int, typer.Option(help="Number of random distractor documents to add.")
    ] = 1500,
    batch_size: Annotated[int, typer.Option(min=1, max=256)] = 128,
) -> None:
    """Index all gold documents plus distractors for a cheap, meaningful benchmark."""
    report = index_benchmark(
        get_settings(),
        question_limit=question_limit,
        distractor_count=distractors,
        batch_size=batch_size,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument()],
    source: Annotated[list[str] | None, typer.Option()] = None,
) -> None:
    response = get_pipeline().ask(question, _sources(source))
    typer.echo(response.model_dump_json(indent=2))


@app.command("benchmark")
def benchmark_command(
    limit: Annotated[int | None, typer.Option()] = None,
    answers: Annotated[Path, typer.Option()] = Path("artifacts/answers.jsonl"),
    report: Annotated[Path, typer.Option()] = Path("artifacts/evaluation.json"),
    retrieval_only: Annotated[
        bool,
        typer.Option(help="Score recall/precision + retrieval latency only (no LLM)."),
    ] = False,
) -> None:
    settings = get_settings()
    result = run_benchmark(
        get_pipeline(),
        settings.questions_file,
        answers,
        report,
        limit,
        retrieval_only=retrieval_only,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8080,
    reload: Annotated[bool, typer.Option()] = False,
) -> None:
    import uvicorn

    uvicorn.run("enterprise_search.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
