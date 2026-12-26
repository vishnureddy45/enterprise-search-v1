from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterprise_search.models import Chunk, SearchHit


@pytest.fixture
def make_chunk():
    def _make(point_id: str, doc_id: str, text: str = "content", index: int = 0) -> Chunk:
        return Chunk(
            point_id=point_id,
            doc_id=doc_id,
            chunk_index=index,
            source="slack",
            title="title",
            text=text,
            path=f"slack/{doc_id}.json",
            token_count=len(text.split()),
        )

    return _make


@pytest.fixture
def make_hit(make_chunk):
    def _make(point_id: str, doc_id: str, score: float, text: str = "content") -> SearchHit:
        return SearchHit(chunk=make_chunk(point_id, doc_id, text), score=score)

    return _make


@pytest.fixture
def slack_document(tmp_path: Path) -> Path:
    root = tmp_path / "sources"
    slack = root / "slack"
    slack.mkdir(parents=True)
    path = slack / "thread.json"
    path.write_text(
        json.dumps(
            {
                "channel": "eng",
                "messages": "alex: hello world\n\nmira: reply here",
                "title_field_name": "channel",
                "content_field_names": ["messages"],
                "dataset_doc_uuid": "dsid_" + "a" * 32,
            }
        ),
        encoding="utf-8",
    )
    return root
