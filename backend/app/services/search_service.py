from __future__ import annotations

from backend.app.core.corpus import load_default_corpus
from backend.app.core.evaluation import (
    default_judgments_path,
    default_query_cases_path,
    evaluate_search,
    load_query_cases,
    load_relevance_judgments,
)
from backend.app.core.models import (
    Document,
    ResultExplanation,
    ScoreBreakdown,
    SearchFilters,
    SearchResponse,
    SearchResult,
)
from backend.app.core.search import SearchEngine


class SearchService:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.engine = SearchEngine(documents)

    @classmethod
    def from_default_corpus(cls) -> "SearchService":
        return cls(load_default_corpus())

    def search(
        self,
        query: str,
        *,
        strategy: str = "reranked",
        filters: SearchFilters | None = None,
        limit: int = 10,
    ) -> dict:
        response = self.engine.search(query, strategy=strategy, filters=filters, limit=limit)
        return serialize_search_response(response)

    def suggestions(self, prefix: str, *, limit: int = 8) -> list[str]:
        return self.engine.suggestions(prefix, limit=limit)

    def facets(self, filters: SearchFilters | None = None) -> dict[str, dict[str, int]]:
        return self.engine.facets(filters)

    def evaluate(self, *, strategy: str = "reranked", k: int = 10) -> dict:
        query_cases = load_query_cases(default_query_cases_path())
        judgments = load_relevance_judgments(default_judgments_path())
        return evaluate_search(self.engine, query_cases, judgments, strategy=strategy, k=k)


def serialize_search_response(response: SearchResponse) -> dict:
    return {
        "query": response.query,
        "strategy": response.strategy,
        "total_candidates": response.total_candidates,
        "results": [serialize_result(result) for result in response.results],
        "facets": response.facets,
    }


def serialize_result(result: SearchResult) -> dict:
    return {
        "rank": result.rank,
        "score": round(result.score, 4),
        "document": serialize_document(result.document),
        "explanation": serialize_explanation(result.explanation),
    }


def serialize_document(document: Document) -> dict:
    return {
        "id": document.id,
        "title": document.title,
        "body": document.body,
        "category": document.category,
        "source": document.source,
        "published_at": document.published_at.isoformat(),
        "tags": list(document.tags),
        "metadata": document.metadata,
    }


def serialize_explanation(explanation: ResultExplanation) -> dict:
    return {
        "matched_terms": list(explanation.matched_terms),
        "title_matches": list(explanation.title_matches),
        "tag_matches": list(explanation.tag_matches),
        "reasons": list(explanation.reasons),
        "score_breakdown": serialize_score_breakdown(explanation.score_breakdown),
    }


def serialize_score_breakdown(score_breakdown: ScoreBreakdown) -> dict:
    return {
        "bm25": score_breakdown.bm25,
        "dense": score_breakdown.dense,
        "hybrid": score_breakdown.hybrid,
        "reranker": score_breakdown.reranker,
        "final": score_breakdown.final,
    }
