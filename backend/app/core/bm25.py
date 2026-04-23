from __future__ import annotations

import math
from collections import Counter, defaultdict

from backend.app.core.models import Document, SearchFilters
from backend.app.core.text import tokenize


class BM25Index:
    def __init__(self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = {document.id: document for document in documents}
        self.k1 = k1
        self.b = b
        self.doc_tokens: dict[str, list[str]] = {}
        self.doc_term_counts: dict[str, Counter[str]] = {}
        self.doc_freqs: defaultdict[str, int] = defaultdict(int)

        for document in documents:
            tokens = tokenize(document.searchable_text)
            counts = Counter(tokens)
            self.doc_tokens[document.id] = tokens
            self.doc_term_counts[document.id] = counts
            for term in counts:
                self.doc_freqs[term] += 1

        self.doc_count = len(documents)
        total_length = sum(len(tokens) for tokens in self.doc_tokens.values())
        self.avg_doc_length = total_length / max(1, self.doc_count)

    def score(self, query: str, filters: SearchFilters | None = None) -> dict[str, float]:
        query_terms = tokenize(query)
        if not query_terms:
            return {}

        scores: dict[str, float] = {}
        active_filters = filters or SearchFilters()
        for document_id, document in self.documents.items():
            if not active_filters.matches(document):
                continue
            score = self._score_document(query_terms, document_id)
            if score > 0:
                scores[document_id] = score
        return scores

    def _score_document(self, query_terms: list[str], document_id: str) -> float:
        doc_length = len(self.doc_tokens[document_id])
        if doc_length == 0:
            return 0.0

        score = 0.0
        counts = self.doc_term_counts[document_id]
        for term in query_terms:
            frequency = counts.get(term, 0)
            if frequency == 0:
                continue
            idf = self._idf(term)
            numerator = frequency * (self.k1 + 1)
            denominator = frequency + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
            score += idf * numerator / denominator
        return score

    def _idf(self, term: str) -> float:
        doc_frequency = self.doc_freqs.get(term, 0)
        return math.log(1 + (self.doc_count - doc_frequency + 0.5) / (doc_frequency + 0.5))
