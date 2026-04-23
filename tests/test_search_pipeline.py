from backend.app.core.corpus import load_default_corpus
from backend.app.core.models import SearchFilters
from backend.app.core.search import SearchEngine


def test_exact_domain_query_promotes_legal_ranking_paper() -> None:
    engine = SearchEngine(load_default_corpus())

    response = engine.search("legal document ranking bm25 reranking", strategy="reranked", limit=3)

    assert response.results[0].document.id == "paper-001"
    assert "bm25" in response.results[0].document.tags
    assert response.results[0].explanation.matched_terms


def test_filtering_limits_results_to_requested_category() -> None:
    engine = SearchEngine(load_default_corpus())

    response = engine.search(
        "policy search filters",
        filters=SearchFilters(category="policy-doc"),
        strategy="hybrid",
        limit=10,
    )

    assert response.results
    assert {result.document.category for result in response.results} == {"policy-doc"}


def test_suggestions_use_tags_titles_and_vocabulary() -> None:
    engine = SearchEngine(load_default_corpus())

    suggestions = engine.suggestions("rer")

    assert "reranking" in suggestions
