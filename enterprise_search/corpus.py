from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from enterprise_search.models import Document


class CorpusFormatError(ValueError):
    pass


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(_render_value(item) for item in value if item is not None)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def load_document(path: Path, corpus_root: Path) -> Document:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusFormatError(f"Cannot read {path}: {exc}") from exc

    doc_id = data.get("dataset_doc_uuid")
    title_field = data.get("title_field_name")
    content_fields = data.get("content_field_names")
    if not isinstance(doc_id, str) or not doc_id.startswith("dsid_"):
        raise CorpusFormatError(f"{path}: missing valid dataset_doc_uuid")
    if not isinstance(title_field, str) or title_field not in data:
        raise CorpusFormatError(f"{path}: invalid title_field_name")
    if not isinstance(content_fields, list) or not content_fields:
        raise CorpusFormatError(f"{path}: invalid content_field_names")

    title = _render_value(data[title_field])
    sections: list[str] = []
    for field_name in content_fields:
        if field_name not in data:
            raise CorpusFormatError(f"{path}: content field {field_name!r} is missing")
        value = _render_value(data[field_name])
        if value:
            sections.append(f"## {field_name}\n{value}")
    if not sections:
        raise CorpusFormatError(f"{path}: all content fields are empty")

    relative = path.relative_to(corpus_root)
    source = relative.parts[0]
    return Document(
        doc_id=doc_id,
        source=source,
        title=title,
        text="\n\n".join(sections),
        path=relative,
        metadata={"content_fields": list(content_fields)},
    )


def iter_document_paths(
    corpus_root: Path, source_types: Sequence[str] | None = None
) -> Iterator[Path]:
    allowed = set(source_types or [])
    if not corpus_root.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_root}")
    for current, dirs, files in os.walk(corpus_root):
        dirs.sort()
        files.sort()
        current_path = Path(current)
        relative = current_path.relative_to(corpus_root)
        if len(relative.parts) == 0 and allowed:
            dirs[:] = [directory for directory in dirs if directory in allowed]
        for filename in files:
            if filename.endswith(".json"):
                yield current_path / filename


def iter_documents(
    corpus_root: Path,
    source_types: Sequence[str] | None = None,
    limit: int | None = None,
    skip_invalid: bool = False,
) -> Iterator[Document]:
    yielded = 0
    for path in iter_document_paths(corpus_root, source_types):
        try:
            document = load_document(path, corpus_root)
        except CorpusFormatError:
            if skip_invalid:
                continue
            raise
        yield document
        yielded += 1
        if limit is not None and yielded >= limit:
            return
