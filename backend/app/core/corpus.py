from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from backend.app.core.models import Document


def document_from_dict(payload: dict[str, Any]) -> Document:
    return Document(
        id=str(payload["id"]),
        title=str(payload["title"]),
        body=str(payload["body"]),
        category=str(payload["category"]),
        source=str(payload["source"]),
        published_at=date.fromisoformat(str(payload["published_at"])),
        tags=tuple(str(tag) for tag in payload.get("tags", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def load_jsonl_corpus(path: str | Path) -> list[Document]:
    corpus_path = Path(path)
    documents: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                documents.append(document_from_dict(json.loads(stripped)))
    return documents


def default_corpus_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"


def load_default_corpus() -> list[Document]:
    return load_jsonl_corpus(default_corpus_path())
