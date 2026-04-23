from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.models import SearchFilters
from backend.app.core.search import SearchEngine


@dataclass(frozen=True)
class QueryCase:
    id: str
    query: str
    filters: SearchFilters = SearchFilters()


@dataclass(frozen=True)
class RelevanceJudgment:
    query_id: str
    document_id: str
    relevance: int


def load_query_cases(path: str | Path) -> list[QueryCase]:
    query_path = Path(path)
    cases: list[QueryCase] = []
    with query_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            cases.append(
                QueryCase(
                    id=str(payload["id"]),
                    query=str(payload["query"]),
                    filters=SearchFilters(
                        category=payload.get("category"),
                        source=payload.get("source"),
                        tags=tuple(payload.get("tags", [])),
                    ),
                )
            )
    return cases


def load_relevance_judgments(path: str | Path) -> dict[str, dict[str, int]]:
    judgments_path = Path(path)
    labels: dict[str, dict[str, int]] = {}
    with judgments_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            query_id = str(row["query_id"])
            document_id = str(row["document_id"])
            labels.setdefault(query_id, {})[document_id] = int(row["relevance"])
    return labels


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], *, k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    return sum(1 for document_id in top_k if document_id in relevant_ids) / k


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], *, k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    return sum(1 for document_id in top_k if document_id in relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for index, document_id in enumerate(ranked_ids, start=1):
        if document_id in relevant_ids:
            return 1 / index
    return 0.0


def ndcg_at_k(ranked_ids: list[str], gains: dict[str, int], *, k: int) -> float:
    if k <= 0:
        return 0.0

    ranked_gains = [gains.get(document_id, 0) for document_id in ranked_ids[:k]]
    ideal_gains = sorted(gains.values(), reverse=True)[:k]
    ideal = _dcg(ideal_gains)
    if math.isclose(ideal, 0.0):
        return 0.0
    return _dcg(ranked_gains) / ideal


def _dcg(gains: list[int]) -> float:
    return sum((2**gain - 1) / math.log2(index + 2) for index, gain in enumerate(gains))


def evaluate_search(
    engine: SearchEngine,
    query_cases: list[QueryCase],
    judgments: dict[str, dict[str, int]],
    *,
    strategy: str = "reranked",
    k: int = 10,
) -> dict:
    rows: list[dict] = []
    totals = {"ndcg": 0.0, "mrr": 0.0, "recall": 0.0, "precision": 0.0}

    for query_case in query_cases:
        response = engine.search(query_case.query, strategy=strategy, filters=query_case.filters, limit=k)
        ranked_ids = [result.document.id for result in response.results]
        gains = judgments.get(query_case.id, {})
        relevant_ids = {document_id for document_id, relevance in gains.items() if relevance > 0}
        row = {
            "query_id": query_case.id,
            "query": query_case.query,
            "top_result": ranked_ids[0] if ranked_ids else None,
            f"ndcg@{k}": ndcg_at_k(ranked_ids, gains, k=k),
            "mrr": reciprocal_rank(ranked_ids, relevant_ids),
            f"recall@{k}": recall_at_k(ranked_ids, relevant_ids, k=k),
            f"precision@{k}": precision_at_k(ranked_ids, relevant_ids, k=k),
        }
        rows.append(row)
        totals["ndcg"] += row[f"ndcg@{k}"]
        totals["mrr"] += row["mrr"]
        totals["recall"] += row[f"recall@{k}"]
        totals["precision"] += row[f"precision@{k}"]

    count = max(1, len(query_cases))
    return {
        "strategy": strategy,
        "k": k,
        "metrics": {
            f"ndcg@{k}": totals["ndcg"] / count,
            "mrr": totals["mrr"] / count,
            f"recall@{k}": totals["recall"] / count,
            f"precision@{k}": totals["precision"] / count,
        },
        "queries": rows,
    }


def default_query_cases_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample_queries.jsonl"


def default_judgments_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "qrels.csv"
