from backend.app.core.evaluation import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_ranking_metrics_reward_relevant_documents_near_top() -> None:
    ranked_ids = ["doc-b", "doc-a", "doc-c", "doc-d"]
    gains = {"doc-a": 3, "doc-c": 1}
    relevant_ids = {"doc-a", "doc-c"}

    assert reciprocal_rank(ranked_ids, relevant_ids) == 0.5
    assert precision_at_k(ranked_ids, relevant_ids, k=3) == 2 / 3
    assert recall_at_k(ranked_ids, relevant_ids, k=3) == 1.0
    assert 0.0 < ndcg_at_k(ranked_ids, gains, k=3) < 1.0


def test_empty_relevance_sets_return_zero() -> None:
    assert reciprocal_rank(["doc-a"], set()) == 0.0
    assert precision_at_k([], {"doc-a"}, k=5) == 0.0
    assert recall_at_k(["doc-a"], set(), k=5) == 0.0
    assert ndcg_at_k(["doc-a"], {}, k=5) == 0.0
