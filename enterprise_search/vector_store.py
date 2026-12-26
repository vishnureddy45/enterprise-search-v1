from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from enterprise_search.models import Chunk, SearchHit
from enterprise_search.sparse import SparseVector


class QdrantHybridStore:
    def __init__(
        self,
        url: str,
        api_key: str | None,
        collection: str,
        dimensions: int,
        path: str | None = None,
    ) -> None:
        # path (embedded, on-disk) takes precedence over a server url.
        if path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = collection
        self.dimensions = dimensions

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if recreate and exists:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dimensions,
                        distance=models.Distance.COSINE,
                        on_disk=True,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=True)
                    )
                },
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, on_disk=True),
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=20_000),
            )
            for field in ("doc_id", "source"):
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    @staticmethod
    def _payload(chunk: Chunk) -> dict[str, Any]:
        return {
            "point_id": chunk.point_id,
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
            "source": chunk.source,
            "title": chunk.title,
            "text": chunk.text,
            "path": chunk.path,
            "token_count": chunk.token_count,
        }

    @staticmethod
    def _chunk(payload: dict[str, Any]) -> Chunk:
        return Chunk(
            point_id=str(payload["point_id"]),
            doc_id=str(payload["doc_id"]),
            chunk_index=int(payload["chunk_index"]),
            source=str(payload["source"]),
            title=str(payload["title"]),
            text=str(payload["text"]),
            path=str(payload["path"]),
            token_count=int(payload["token_count"]),
        )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[SparseVector],
    ) -> None:
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("Chunk and vector batch lengths do not match")
        points = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk.point_id,
                    vector={
                        "dense": list(dense),
                        "sparse": models.SparseVector(
                            indices=sparse.indices, values=sparse.values
                        ),
                    },
                    payload=self._payload(chunk),
                )
            )
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    @staticmethod
    def _filter(source_types: Sequence[str] | None) -> models.Filter | None:
        if not source_types:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source", match=models.MatchAny(any=list(source_types))
                )
            ]
        )

    def search_dense(
        self, vector: Sequence[float], limit: int, source_types: Sequence[str] | None = None
    ) -> list[SearchHit]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=list(vector),
            using="dense",
            query_filter=self._filter(source_types),
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk=self._chunk(dict(point.payload or {})),
                score=float(point.score),
                dense_score=float(point.score),
            )
            for point in response.points
        ]

    def search_sparse(
        self, vector: SparseVector, limit: int, source_types: Sequence[str] | None = None
    ) -> list[SearchHit]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=models.SparseVector(indices=vector.indices, values=vector.values),
            using="sparse",
            query_filter=self._filter(source_types),
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk=self._chunk(dict(point.payload or {})),
                score=float(point.score),
                sparse_score=float(point.score),
            )
            for point in response.points
        ]

    def is_ready(self) -> bool:
        try:
            return self.client.collection_exists(self.collection)
        except Exception:
            return False

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()
