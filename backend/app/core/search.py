from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date

from backend.app.core.bm25 import BM25Index
from backend.app.core.dense import DenseIndex
from backend.app.core.models import (
    Document,
    ResultExplanation,
    ScoreBreakdown,
    SearchFilters,
    SearchResponse,
    SearchResult,
)
from backend.app.core.text import min_max_normalize, query_ngrams, tokenize, unique_terms


class SearchEngine:
    def __init__(self, documents: list[Document], *, lexical_weight: float = 0.55) -> None:
        self.documents = {document.id: document for document in documents}
        self.lexical_weight = lexical_weight
        self.semantic_weight = 1.0 - lexical_weight
        self.bm25 = BM25Index(documents)
        self.dense = DenseIndex(documents)

    def search(
        self,
        query: str,
        *,
        strategy: str = "reranked",
        filters: SearchFilters | None = None,
        limit: int = 10,
    ) -> SearchResponse:
        clean_strategy = strategy.lower()
        active_filters = filters or SearchFilters()
        bm25_scores = self.bm25.score(query, active_filters)
        dense_scores = self.dense.score(query, active_filters)
        candidates = set(bm25_scores) | set(dense_scores)

        normalized_bm25 = min_max_normalize({doc_id: bm25_scores.get(doc_id, 0.0) for doc_id in candidates})
        normalized_dense = min_max_normalize({doc_id: dense_scores.get(doc_id, 0.0) for doc_id in candidates})
        hybrid_scores = {
            doc_id: self.lexical_weight * normalized_bm25.get(doc_id, 0.0)
            + self.semantic_weight * normalized_dense.get(doc_id, 0.0)
            for doc_id in candidates
        }

        if clean_strategy == "keyword":
            ranked_scores = bm25_scores
        elif clean_strategy == "dense":
            ranked_scores = dense_scores
        elif clean_strategy == "hybrid":
            ranked_scores = hybrid_scores
        elif clean_strategy == "reranked":
            ranked_scores = self._rerank(query, hybrid_scores, normalized_bm25, normalized_dense)
        else:
            raise ValueError(f"Unknown ranking strategy: {strategy}")

        ranked_ids = sorted(ranked_scores, key=lambda doc_id: (-ranked_scores[doc_id], doc_id))
        results = tuple(
            SearchResult(
                document=self.documents[document_id],
                rank=rank,
                score=ranked_scores[document_id],
                explanation=self._explain(
                    query=query,
                    document=self.documents[document_id],
                    bm25=normalized_bm25.get(document_id, 0.0),
                    dense=normalized_dense.get(document_id, 0.0),
                    hybrid=hybrid_scores.get(document_id, 0.0),
                    final=ranked_scores[document_id],
                ),
            )
            for rank, document_id in enumerate(ranked_ids[:limit], start=1)
        )

        return SearchResponse(
            query=query,
            strategy=clean_strategy,
            total_candidates=len(candidates),
            results=results,
            facets=self.facets(active_filters),
        )

    def facets(self, filters: SearchFilters | None = None) -> dict[str, dict[str, int]]:
        active_filters = filters or SearchFilters()
        category_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        tag_counts: Counter[str] = Counter()

        for document in self.documents.values():
            if active_filters.matches(document):
                category_counts[document.category] += 1
                source_counts[document.source] += 1
                tag_counts.update(document.tags)

        return {
            "category": dict(sorted(category_counts.items())),
            "source": dict(sorted(source_counts.items())),
            "tags": dict(sorted(tag_counts.items())),
        }

    def suggestions(self, prefix: str, *, limit: int = 8) -> list[str]:
        normalized_prefix = prefix.lower().strip()
        if not normalized_prefix:
            return []

        candidates: defaultdict[str, int] = defaultdict(int)
        for document in self.documents.values():
            title_tokens = tokenize(document.title)
            body_tokens = tokenize(document.body)
            for token in title_tokens:
                if token.startswith(normalized_prefix):
                    candidates[token] += 4
            for tag in document.tags:
                lowered = tag.lower()
                if lowered.startswith(normalized_prefix):
                    candidates[lowered] += 6
            for token in body_tokens:
                if token.startswith(normalized_prefix):
                    candidates[token] += 1

        ordered = sorted(candidates, key=lambda term: (-candidates[term], term))
        return ordered[:limit]

    def _rerank(
        self,
        query: str,
        hybrid_scores: dict[str, float],
        normalized_bm25: dict[str, float],
        normalized_dense: dict[str, float],
    ) -> dict[str, float]:
        query_terms = set(tokenize(query))
        query_phrases = query_ngrams(tokenize(query), n=2)
        today = date.today()
        reranked: dict[str, float] = {}

        for document_id, hybrid_score in hybrid_scores.items():
            document = self.documents[document_id]
            title_terms = unique_terms(document.title)
            body_terms = unique_terms(document.body)
            tag_terms = {tag.lower() for tag in document.tags}
            text = document.searchable_text.lower()

            title_overlap = len(query_terms & title_terms) / max(1, len(query_terms))
            body_overlap = len(query_terms & body_terms) / max(1, len(query_terms))
            tag_overlap = len(query_terms & tag_terms) / max(1, len(query_terms))
            phrase_overlap = sum(1 for phrase in query_phrases if phrase in text) / max(1, len(query_phrases))
            age_years = max(0.0, (today - document.published_at).days / 365.25)
            recency_boost = max(0.0, 1.0 - min(age_years, 6.0) / 6.0)
            source_quality = float(document.metadata.get("source_quality", 0.5))

            reranker_signal = (
                0.24 * title_overlap
                + 0.12 * body_overlap
                + 0.12 * tag_overlap
                + 0.16 * phrase_overlap
                + 0.06 * recency_boost
                + 0.08 * source_quality
            )
            reranked[document_id] = (
                0.74 * hybrid_score
                + 0.14 * normalized_bm25.get(document_id, 0.0)
                + 0.08 * normalized_dense.get(document_id, 0.0)
                + reranker_signal
            )
        return reranked

    def _explain(
        self,
        *,
        query: str,
        document: Document,
        bm25: float,
        dense: float,
        hybrid: float,
        final: float,
    ) -> ResultExplanation:
        query_terms = set(tokenize(query))
        document_terms = unique_terms(document.searchable_text)
        title_terms = unique_terms(document.title)
        tag_terms = {tag.lower() for tag in document.tags}
        matched_terms = tuple(sorted(query_terms & document_terms))
        title_matches = tuple(sorted(query_terms & title_terms))
        tag_matches = tuple(sorted(query_terms & tag_terms))
        reranker_delta = final - hybrid

        reasons = []
        if matched_terms:
            reasons.append(f"Matched domain terms: {', '.join(matched_terms[:5])}")
        if title_matches:
            reasons.append(f"Title match boosted: {', '.join(title_matches)}")
        if tag_matches:
            reasons.append(f"Facet tag match: {', '.join(tag_matches)}")
        if dense >= bm25 and dense > 0:
            reasons.append("Semantic similarity contributed strongly")
        if reranker_delta > 0.15:
            reasons.append("Reranker promoted this result using field and metadata signals")
        if not reasons:
            reasons.append("Retrieved through hybrid candidate generation")

        return ResultExplanation(
            matched_terms=matched_terms,
            title_matches=title_matches,
            tag_matches=tag_matches,
            reasons=tuple(reasons),
            score_breakdown=ScoreBreakdown(
                bm25=round(bm25, 4),
                dense=round(dense, 4),
                hybrid=round(hybrid, 4),
                reranker=round(reranker_delta, 4),
                final=round(final, 4),
            ),
        )
