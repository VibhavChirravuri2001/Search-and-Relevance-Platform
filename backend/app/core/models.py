from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str
    category: str
    source: str
    published_at: date
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        return " ".join((self.title, self.body, self.category, self.source, " ".join(self.tags)))


@dataclass(frozen=True)
class SearchFilters:
    category: str | None = None
    source: str | None = None
    after: date | None = None
    before: date | None = None
    tags: tuple[str, ...] = ()

    def matches(self, document: Document) -> bool:
        if self.category and document.category.lower() != self.category.lower():
            return False
        if self.source and document.source.lower() != self.source.lower():
            return False
        if self.after and document.published_at < self.after:
            return False
        if self.before and document.published_at > self.before:
            return False
        if self.tags:
            doc_tags = {tag.lower() for tag in document.tags}
            if not all(tag.lower() in doc_tags for tag in self.tags):
                return False
        return True


@dataclass(frozen=True)
class ScoreBreakdown:
    bm25: float
    dense: float
    hybrid: float
    reranker: float
    final: float


@dataclass(frozen=True)
class ResultExplanation:
    matched_terms: tuple[str, ...]
    title_matches: tuple[str, ...]
    tag_matches: tuple[str, ...]
    reasons: tuple[str, ...]
    score_breakdown: ScoreBreakdown


@dataclass(frozen=True)
class SearchResult:
    document: Document
    rank: int
    score: float
    explanation: ResultExplanation


@dataclass(frozen=True)
class SearchResponse:
    query: str
    strategy: str
    total_candidates: int
    results: tuple[SearchResult, ...]
    facets: dict[str, dict[str, int]]
