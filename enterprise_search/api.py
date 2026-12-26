from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from enterprise_search.config import get_settings
from enterprise_search.dependencies import get_pipeline, get_store, missing_requirements
from enterprise_search.generation import GenerationContractError
from enterprise_search.models import AskRequest, AskResponse
from enterprise_search.pipeline import SearchPipeline
from enterprise_search.telemetry import configure_telemetry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_telemetry(get_settings())
    yield


app = FastAPI(
    title="Enterprise Search",
    version="0.1.0",
    description="Hybrid enterprise question answering with enforced citations.",
    lifespan=lifespan,
)


@app.middleware("http")
async def latency_header(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["Server-Timing"] = f"total;dur={(time.perf_counter() - started) * 1000:.2f}"
    return response


@app.exception_handler(GenerationContractError)
async def generation_error_handler(_: Request, exc: GenerationContractError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, Any]:
    settings = get_settings()
    missing = missing_requirements(settings)
    qdrant_ready = get_store().is_ready()
    ready_now = not missing and qdrant_ready
    if not ready_now:
        raise HTTPException(
            status_code=503,
            detail={"missing": missing, "qdrant_collection_ready": qdrant_ready},
        )
    return {"status": "ready", "qdrant_collection_ready": True}


@app.post("/v1/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    pipeline: Annotated[SearchPipeline, Depends(get_pipeline)],
) -> AskResponse:
    return pipeline.ask(request.question, request.source_types)
