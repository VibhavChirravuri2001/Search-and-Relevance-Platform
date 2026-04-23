# Roadmap

## Phase 1: Repo Bootstrap

- Define product framing.
- Document the architecture.
- Add a runnable local implementation plan.

## Phase 2: Search Core

- Add document models and sample corpus loader.
- Implement tokenization and BM25 retrieval.
- Implement deterministic dense retrieval for offline development.
- Add hybrid scoring and reranking.
- Return result explanations.

## Phase 3: API and Evaluation

- Expose FastAPI endpoints for search, suggestions, facets, and evaluation.
- Add labeled relevance judgments.
- Implement nDCG@10, MRR, Recall@K, and Precision@K.
- Add regression tests for ranking quality.

## Phase 4: Debug UI

- Build a lightweight relevance debugging UI.
- Compare keyword, dense, hybrid, and reranked strategies.
- Show facets, filters, and why-this-result explanations.

## Phase 5: Production Integrations

- Add OpenSearch or Elasticsearch indexing adapters.
- Add Sentence Transformers embedding adapter.
- Store labels and evaluation runs in PostgreSQL.
- Cache hot queries in Redis.
- Add CI and deployment documentation.
