from __future__ import annotations

import hashlib
import sqlite3
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SQLiteEmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings "
            "(cache_key TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, vector BLOB NOT NULL)"
        )
        self.connection.commit()

    def get(self, key: str) -> list[float] | None:
        row = self.connection.execute(
            "SELECT dimensions, vector FROM embeddings WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        dimensions, blob = row
        return list(struct.unpack(f"<{dimensions}f", blob))

    def put(self, key: str, vector: Sequence[float]) -> None:
        blob = struct.pack(f"<{len(vector)}f", *vector)
        self.connection.execute(
            "INSERT OR REPLACE INTO embeddings(cache_key, dimensions, vector) VALUES (?, ?, ?)",
            (key, len(vector), blob),
        )

    def commit(self) -> None:
        self.connection.commit()


class CachedEmbedder:
    """Shared document/query caching keyed by model, dimensions, and text."""

    def __init__(self, model: str, dimensions: int, cache_path: Path) -> None:
        self.model = model
        self.dimensions = dimensions
        self.cache = SQLiteEmbeddingCache(cache_path)

    def _key(self, text: str, kind: str) -> str:
        raw = f"{self.model}:{self.dimensions}:{kind}:{text}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _validate(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise RuntimeError(
                f"Model '{self.model}' returned {len(vector)} dimensions but "
                f"{self.dimensions} are configured. Set EMBEDDING_DIMENSIONS to match."
            )
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        output: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        missing_keys: list[str] = []
        for index, text in enumerate(texts):
            key = self._key(text, "doc")
            cached = self.cache.get(key)
            if cached is None:
                missing_texts.append(text)
                missing_indices.append(index)
                missing_keys.append(key)
            else:
                output[index] = cached
        if missing_texts:
            vectors = self._encode_documents(missing_texts)
            for index, key, vector in zip(missing_indices, missing_keys, vectors, strict=True):
                checked = self._validate(vector)
                output[index] = checked
                self.cache.put(key, checked)
            self.cache.commit()
        return [vector for vector in output if vector is not None]

    def embed_query(self, text: str) -> list[float]:
        key = self._key(text, "query")
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        vector = self._validate(self._encode_query(text))
        self.cache.put(key, vector)
        self.cache.commit()
        return vector

    def _encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def _encode_query(self, text: str) -> list[float]:
        raise NotImplementedError


class FastEmbedEmbedder(CachedEmbedder):
    """Local, free dense embeddings via fastembed (ONNX, CPU).

    Default model BAAI/bge-small-en-v1.5 (384 dims). fastembed applies the
    model's query/passage instructions automatically through query_embed and
    passage_embed, which matters for instruction-tuned BGE models.
    """

    def __init__(self, model: str, dimensions: int, cache_path: Path) -> None:
        super().__init__(model, dimensions, cache_path)
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)

    def _encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [float(value) for value in vector]
            for vector in self._model.passage_embed(list(texts))
        ]

    def _encode_query(self, text: str) -> list[float]:
        vector = next(iter(self._model.query_embed([text])))
        return [float(value) for value in vector]


class OpenAIEmbedder(CachedEmbedder):
    """Paid alternative (disabled by default). Uses OpenAI text embeddings."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        cache_path: Path,
        max_retries: int = 6,
    ) -> None:
        super().__init__(model, dimensions, cache_path)
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.max_retries = max_retries

    def _request(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    dimensions=self.dimensions,
                    input=texts,
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                return [item.embedding for item in ordered]
            except Exception:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(min(30.0, 0.5 * (2**attempt)))
        raise AssertionError("unreachable")

    def _encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._request(list(texts))

    def _encode_query(self, text: str) -> list[float]:
        return self._request([text])[0]
