from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterprise_search.corpus import CorpusFormatError, iter_documents, load_document


def test_load_document_extracts_title_and_content(slack_document: Path):
    path = slack_document / "slack" / "thread.json"
    document = load_document(path, slack_document)
    assert document.doc_id == "dsid_" + "a" * 32
    assert document.source == "slack"
    assert document.title == "eng"
    assert "hello world" in document.text
    assert str(document.path) == "slack/thread.json"


def test_iter_documents_respects_source_filter(slack_document: Path):
    gmail = slack_document / "gmail"
    gmail.mkdir()
    (gmail / "mail.json").write_text(
        json.dumps(
            {
                "subject": "hi",
                "body": "body text",
                "title_field_name": "subject",
                "content_field_names": ["body"],
                "dataset_doc_uuid": "dsid_" + "b" * 32,
            }
        ),
        encoding="utf-8",
    )
    slack_only = list(iter_documents(slack_document, source_types=["slack"]))
    assert {d.source for d in slack_only} == {"slack"}


def test_load_document_rejects_missing_uuid(tmp_path: Path):
    root = tmp_path / "sources" / "slack"
    root.mkdir(parents=True)
    bad = root / "bad.json"
    bad.write_text(
        json.dumps(
            {"channel": "eng", "messages": "x", "title_field_name": "channel",
             "content_field_names": ["messages"]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(CorpusFormatError):
        load_document(bad, tmp_path / "sources")
