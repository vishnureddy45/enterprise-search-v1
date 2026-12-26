from __future__ import annotations

import json
import random
import statistics
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from enterprise_search.chunking import SourceAwareChunker
from enterprise_search.config import Settings
from enterprise_search.corpus import CorpusFormatError, iter_documents, load_document
from enterprise_search.embeddings import FastEmbedEmbedder
from enterprise_search.models import Chunk
from enterprise_search.sparse import BM25SparseEncoder
from enterprise_search.vector_store import QdrantHybridStore


@dataclass(frozen=True, slots=True)
class CorpusReport:
    documents: int
    chunks: int
    documents_by_source: dict[str, int]
    chunk_tokens_p50: float
    chunk_tokens_p95: float
    max_chunk_tokens: int


def iter_chunks(
    settings: Settings,
    source_types: Sequence[str] | None = None,
    limit: int | None = None,
) -> Iterator[Chunk]:
    chunker = SourceAwareChunker()
    documents = iter_documents(
        settings.corpus_dir, source_types=source_types, limit=limit
    )
    yield from chunker.split_many(documents)


def inspect_corpus(
    settings: Settings,
    source_types: Sequence[str] | None = None,
    limit: int | None = None,
) -> CorpusReport:
    source_counts: Counter[str] = Counter()
    token_counts: list[int] = []
    seen_documents: set[str] = set()
    for chunk in iter_chunks(settings, source_types, limit):
        seen_documents.add(chunk.doc_id)
        source_counts[chunk.source] += int(chunk.chunk_index == 0)
        token_counts.append(chunk.token_count)
    if not token_counts:
        raise ValueError("No chunks found")
    ordered = sorted(token_counts)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return CorpusReport(
        documents=len(seen_documents),
        chunks=len(token_counts),
        documents_by_source=dict(sorted(source_counts.items())),
        chunk_tokens_p50=statistics.median(token_counts),
        chunk_tokens_p95=float(ordered[p95_index]),
        max_chunk_tokens=max(token_counts),
    )


def fit_sparse_encoder(
    settings: Settings,
    source_types: Sequence[str] | None = None,
    limit: int | None = None,
) -> BM25SparseEncoder:
    encoder = BM25SparseEncoder()
    encoder.fit(
        chunk.embedding_text for chunk in iter_chunks(settings, source_types, limit)
    )
    encoder.save(settings.sparse_stats_path)
    return encoder


def _build_store(settings: Settings) -> QdrantHybridStore:
    return QdrantHybridStore(
        url=settings.qdrant_url,
        api_key=(
            settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None
        ),
        collection=settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
        path=settings.qdrant_path,
    )


def _gold_doc_ids(questions_file: str, question_limit: int | None) -> list[str]:
    gold: list[str] = []
    seen: set[str] = set()
    with open(questions_file, encoding="utf-8") as handle:
        count = 0
        for line in handle:
            if not line.strip():
                continue
            count += 1
            if question_limit is not None and count > question_limit:
                break
            for doc_id in json.loads(line).get("expected_doc_ids", []) or []:
                if doc_id not in seen:
                    seen.add(doc_id)
                    gold.append(doc_id)
    return gold


def index_benchmark(
    settings: Settings,
    question_limit: int | None = None,
    distractor_count: int = 1500,
    batch_size: int = 128,
    seed: int = 0,
) -> dict[str, float | int]:
    """Index every gold document the questions reference, plus random distractors.

    This produces a meaningful but cheap retrieval benchmark without embedding
    the full ~500k-document corpus. Context precision is optimistic relative to
    full-corpus serving because the distractor pool is small; recall is honest.
    """
    uuid_index: dict[str, str] = json.loads(
        settings.uuid_index_path.read_text(encoding="utf-8")
    )
    gold_ids = _gold_doc_ids(str(settings.questions_file), question_limit)
    gold_present = [doc_id for doc_id in gold_ids if doc_id in uuid_index]

    rng = random.Random(seed)
    gold_set = set(gold_present)
    distractor_pool = [doc_id for doc_id in uuid_index if doc_id not in gold_set]
    distractors = rng.sample(
        distractor_pool, min(distractor_count, len(distractor_pool))
    )
    target_ids = gold_present + distractors

    chunker = SourceAwareChunker()
    chunks: list[Chunk] = []
    missing_docs = 0
    for doc_id in target_ids:
        path = settings.corpus_dir / uuid_index[doc_id]
        try:
            document = load_document(path, settings.corpus_dir)
        except (CorpusFormatError, OSError):
            missing_docs += 1
            continue
        chunks.extend(chunker.split(document))

    sparse_encoder = BM25SparseEncoder()
    sparse_encoder.fit(chunk.embedding_text for chunk in chunks)
    sparse_encoder.save(settings.sparse_stats_path)

    embedder = FastEmbedEmbedder(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        cache_path=settings.embedding_cache_path,
    )
    store = _build_store(settings)
    store.ensure_collection(recreate=True)

    started = time.perf_counter()
    indexed = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([item.embedding_text for item in batch])
        sparse = [sparse_encoder.encode_document(item.embedding_text) for item in batch]
        store.upsert(batch, vectors, sparse)
        indexed += len(batch)
        print(f"Indexed {indexed:,}/{len(chunks):,} chunks", flush=True)
    elapsed = time.perf_counter() - started
    store.close()

    return {
        "gold_referenced": len(gold_ids),
        "gold_indexed": len(gold_present),
        "distractors": len(distractors),
        "documents_indexed": len(target_ids) - missing_docs,
        "chunks_indexed": indexed,
        "elapsed_seconds": round(elapsed, 3),
    }


def index_corpus(
    settings: Settings,
    source_types: Sequence[str] | None = None,
    limit: int | None = None,
    batch_size: int = 64,
    recreate: bool = False,
) -> dict[str, float | int]:
    if settings.sparse_stats_path.exists():
        sparse_encoder = BM25SparseEncoder.load(settings.sparse_stats_path)
    else:
        sparse_encoder = fit_sparse_encoder(settings, source_types, limit)

    # Free, local dense embeddings. For the paid OpenAI path, swap in
    # OpenAIEmbedder (see embeddings.py) and set OPENAI_API_KEY.
    embedder = FastEmbedEmbedder(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        cache_path=settings.embedding_cache_path,
    )
    store = QdrantHybridStore(
        url=settings.qdrant_url,
        api_key=(
            settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None
        ),
        collection=settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
        path=settings.qdrant_path,
    )
    store.ensure_collection(recreate=recreate)

    started = time.perf_counter()
    indexed = 0
    batch: list[Chunk] = []

    def flush(current: list[Chunk]) -> int:
        vectors = embedder.embed_documents([item.embedding_text for item in current])
        sparse = [sparse_encoder.encode_document(item.embedding_text) for item in current]
        store.upsert(current, vectors, sparse)
        return len(current)

    for chunk in iter_chunks(settings, source_types, limit):
        batch.append(chunk)
        if len(batch) < batch_size:
            continue
        indexed += flush(batch)
        print(f"Indexed {indexed:,} chunks", flush=True)
        batch = []
    if batch:
        indexed += flush(batch)
    elapsed = time.perf_counter() - started
    store.close()
    return {
        "chunks_indexed": indexed,
        "elapsed_seconds": round(elapsed, 3),
        "chunks_per_second": round(indexed / elapsed, 3) if elapsed else 0.0,
    }
