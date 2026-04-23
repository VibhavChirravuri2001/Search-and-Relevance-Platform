from __future__ import annotations

from backend.app.core.models import Document, SearchFilters
from backend.app.core.text import cosine, hashed_embedding


class DenseIndex:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = {document.id: document for document in documents}
        self.embeddings = {
            document.id: hashed_embedding(f"{document.title}. {document.body}. {' '.join(document.tags)}")
            for document in documents
        }

    def score(self, query: str, filters: SearchFilters | None = None) -> dict[str, float]:
        query_embedding = hashed_embedding(query)
        active_filters = filters or SearchFilters()
        scores: dict[str, float] = {}
        for document_id, document in self.documents.items():
            if not active_filters.matches(document):
                continue
            similarity = cosine(query_embedding, self.embeddings[document_id])
            if similarity > 0:
                scores[document_id] = similarity
        return scores
