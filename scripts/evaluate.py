from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.corpus import load_default_corpus
from backend.app.core.evaluation import (
    default_judgments_path,
    default_query_cases_path,
    evaluate_search,
    load_query_cases,
    load_relevance_judgments,
)
from backend.app.core.search import SearchEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ranking strategy on the sample relevance set.")
    parser.add_argument("--strategy", default="reranked", choices=["keyword", "dense", "hybrid", "reranked"])
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    engine = SearchEngine(load_default_corpus())
    query_cases = load_query_cases(default_query_cases_path())
    judgments = load_relevance_judgments(default_judgments_path())
    report = evaluate_search(engine, query_cases, judgments, strategy=args.strategy, k=args.k)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
