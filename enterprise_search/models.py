from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    source: str
    title: str
    text: str
    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    point_id: str
    doc_id: str
    chunk_index: int
    source: str
    title: str
    text: str
    path: str
    token_count: int

    @property
    def citation_id(self) -> str:
        return self.point_id

    @property
    def embedding_text(self) -> str:
        return f"Title: {self.title}\nSource: {self.source}\n\n{self.text}"


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    hits: list[SearchHit]
    timings_ms: dict[str, float]


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)


class GroundedAnswer(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    insufficient_evidence: bool = False


class Citation(BaseModel):
    citation_id: str
    document_id: str
    chunk_index: int
    source: str
    title: str
    path: str
    excerpt: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    source_types: list[str] | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_document_ids: list[str]
    insufficient_evidence: bool
    latency_ms: dict[str, float]
