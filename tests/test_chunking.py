from __future__ import annotations

from pathlib import Path

from enterprise_search.chunking import POLICIES, SourceAwareChunker
from enterprise_search.corpus import load_document
from enterprise_search.models import Document


def test_short_document_is_single_chunk(slack_document: Path):
    document = load_document(slack_document / "slack" / "thread.json", slack_document)
    chunks = SourceAwareChunker().split(document)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].doc_id == document.doc_id


def test_chunk_ids_are_deterministic(slack_document: Path):
    document = load_document(slack_document / "slack" / "thread.json", slack_document)
    first = SourceAwareChunker().split(document)
    second = SourceAwareChunker().split(document)
    assert [c.point_id for c in first] == [c.point_id for c in second]


def test_long_document_respects_token_budget():
    policy = POLICIES["slack"]
    paragraphs = "\n\n".join(f"message number {i} " * 40 for i in range(60))
    document = Document(
        doc_id="dsid_" + "c" * 32,
        source="slack",
        title="big thread",
        text=paragraphs,
        path=Path("slack/big.json"),
    )
    chunks = SourceAwareChunker().split(document)
    assert len(chunks) > 1
    # A small tolerance accounts for the title/source prefix in embedding text.
    assert all(c.token_count <= policy.target_tokens + 20 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
