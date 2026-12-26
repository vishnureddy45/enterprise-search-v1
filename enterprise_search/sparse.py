from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_./:-]*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True, slots=True)
class BM25Stats:
    document_count: int
    average_length: float
    document_frequencies: dict[int, int]


class BM25SparseEncoder:
    """A deterministic feature-hashed BM25 encoder for Qdrant sparse vectors."""

    def __init__(self, stats: BM25Stats | None = None, k1: float = 1.2, b: float = 0.75):
        self.stats = stats
        self.k1 = k1
        self.b = b

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return _TOKEN_PATTERN.findall(text.lower())

    @staticmethod
    def feature_id(token: str) -> int:
        return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF

    def fit(self, texts: Iterable[str]) -> BM25Stats:
        frequencies: Counter[int] = Counter()
        count = 0
        total_length = 0
        for text in texts:
            indices = [self.feature_id(token) for token in self.tokenize(text)]
            frequencies.update(set(indices))
            total_length += len(indices)
            count += 1
        if count == 0:
            raise ValueError("Cannot fit sparse encoder on an empty corpus")
        self.stats = BM25Stats(count, total_length / count, dict(frequencies))
        return self.stats

    def _idf(self, index: int) -> float:
        if self.stats is None:
            raise RuntimeError("Sparse encoder is not fitted")
        df = self.stats.document_frequencies.get(index, 0)
        n = self.stats.document_count
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def encode_document(self, text: str) -> SparseVector:
        if self.stats is None:
            raise RuntimeError("Sparse encoder is not fitted")
        counts = Counter(self.feature_id(token) for token in self.tokenize(text))
        length = sum(counts.values())
        average = max(self.stats.average_length, 1.0)
        pairs: list[tuple[int, float]] = []
        for index, tf in counts.items():
            denominator = tf + self.k1 * (1 - self.b + self.b * length / average)
            weight = self._idf(index) * (tf * (self.k1 + 1)) / denominator
            pairs.append((index, weight))
        pairs.sort()
        return SparseVector(
            indices=[index for index, _ in pairs],
            values=[value for _, value in pairs],
        )

    def encode_query(self, text: str) -> SparseVector:
        counts = Counter(self.feature_id(token) for token in self.tokenize(text))
        pairs = sorted(
            (index, self._idf(index) * (1.0 + math.log(tf)))
            for index, tf in counts.items()
        )
        return SparseVector(
            indices=[index for index, _ in pairs],
            values=[value for _, value in pairs],
        )

    def save(self, path: Path) -> None:
        if self.stats is None:
            raise RuntimeError("Sparse encoder is not fitted")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "document_count": self.stats.document_count,
            "average_length": self.stats.average_length,
            "document_frequencies": self.stats.document_frequencies,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> BM25SparseEncoder:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported sparse statistics version: {payload.get('version')}")
        stats = BM25Stats(
            document_count=int(payload["document_count"]),
            average_length=float(payload["average_length"]),
            document_frequencies={
                int(key): int(value)
                for key, value in payload["document_frequencies"].items()
            },
        )
        return cls(stats=stats)
