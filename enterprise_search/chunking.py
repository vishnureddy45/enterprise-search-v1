from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

import tiktoken

from enterprise_search.models import Chunk, Document


@dataclass(frozen=True, slots=True)
class ChunkPolicy:
    target_tokens: int
    overlap_tokens: int


POLICIES: dict[str, ChunkPolicy] = {
    "slack": ChunkPolicy(420, 60),
    "gmail": ChunkPolicy(520, 70),
    "fireflies": ChunkPolicy(650, 90),
    "confluence": ChunkPolicy(760, 100),
    "google_drive": ChunkPolicy(760, 100),
    "github": ChunkPolicy(620, 80),
    "jira": ChunkPolicy(620, 80),
    "linear": ChunkPolicy(620, 80),
    "hubspot": ChunkPolicy(520, 70),
}
DEFAULT_POLICY = ChunkPolicy(620, 80)


class SourceAwareChunker:
    """Token-safe chunking with source-specific sizes and paragraph boundaries."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding = tiktoken.get_encoding(encoding_name)

    def _tokens(self, text: str) -> list[int]:
        return self.encoding.encode(text, disallowed_special=())

    def _split_long_block(self, block: str, policy: ChunkPolicy) -> list[str]:
        tokens = self._tokens(block)
        if len(tokens) <= policy.target_tokens:
            return [block]
        stride = policy.target_tokens - policy.overlap_tokens
        pieces: list[str] = []
        for start in range(0, len(tokens), stride):
            piece = self.encoding.decode(tokens[start : start + policy.target_tokens])
            pieces.append(piece.strip())
            if start + policy.target_tokens >= len(tokens):
                break
        return pieces

    def _blocks(self, document: Document) -> list[str]:
        # Generated source documents use blank lines for messages, headings, and
        # structured fields. Keeping these units intact improves citation excerpts.
        blocks = re.split(r"\n\s*\n", document.text)
        return [block.strip() for block in blocks if block.strip()]

    def split(self, document: Document) -> list[Chunk]:
        policy = POLICIES.get(document.source, DEFAULT_POLICY)
        blocks: list[str] = []
        for block in self._blocks(document):
            blocks.extend(self._split_long_block(block, policy))

        groups: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for block in blocks:
            block_tokens = len(self._tokens(block))
            separator_tokens = 2 if current else 0
            if current and current_tokens + separator_tokens + block_tokens > policy.target_tokens:
                groups.append("\n\n".join(current))
                overlap: list[str] = []
                overlap_count = 0
                for prior in reversed(current):
                    size = len(self._tokens(prior))
                    if overlap_count + size > policy.overlap_tokens:
                        break
                    overlap.insert(0, prior)
                    overlap_count += size
                current = overlap
                current_tokens = overlap_count
                if current and current_tokens + 2 + block_tokens > policy.target_tokens:
                    current = []
                    current_tokens = 0
            current.append(block)
            current_tokens += block_tokens + (2 if len(current) > 1 else 0)
        if current:
            groups.append("\n\n".join(current))

        chunks: list[Chunk] = []
        for index, text in enumerate(groups):
            raw = f"{document.doc_id}:chunk:{index}"
            point_id = str(uuid.UUID(hashlib.md5(raw.encode("utf-8")).hexdigest()))
            chunks.append(
                Chunk(
                    point_id=point_id,
                    doc_id=document.doc_id,
                    chunk_index=index,
                    source=document.source,
                    title=document.title,
                    text=text,
                    path=str(document.path),
                    token_count=len(self._tokens(text)),
                )
            )
        return chunks

    def split_many(self, documents: Iterable[Document]) -> Iterable[Chunk]:
        for document in documents:
            yield from self.split(document)
