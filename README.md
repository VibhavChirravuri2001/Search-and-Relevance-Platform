# Search and Relevance Platform

A domain search platform for specialized content that combines keyword retrieval, semantic retrieval, hybrid ranking, reranking, and relevance evaluation.

The project is framed as a search relevance engineering system rather than a BM25-vs-embeddings benchmark. Its goal is to improve discoverability for domain-specific corpora such as policy documents, research papers, support tickets, course material, or internal enterprise knowledge.

## Product Goals

- Ingest a domain corpus with useful metadata.
- Retrieve candidates through lexical and semantic pipelines.
- Merge and rerank results with explainable relevance signals.
- Support filters, facets, query suggestions, and relevance debugging.
- Track quality through nDCG@10, MRR, Recall@K, Precision@K, and regression tests.

## Planned Stack

- FastAPI for the search and evaluation API.
- Python ranking core with BM25, dense retrieval, hybrid scoring, and reranking.
- Sentence Transformers for production dense embeddings.
- OpenSearch or Elasticsearch for production indexing.
- PostgreSQL for relevance labels and evaluation history.
- Redis for query/result caching.
- Optional React debug UI for ranking comparison and explanations.

The repository starts with a local deterministic implementation so it can run without infrastructure, then exposes clean extension points for OpenSearch, Sentence Transformers, PostgreSQL, and Redis.

## MVP Scope

- Sample research-paper corpus.
- Keyword retrieval.
- Deterministic dense retrieval.
- Hybrid ranking.
- Reranking.
- `/search`, `/suggest`, `/facets`, and `/evaluate` API endpoints.
- Search result explanations.
- Evaluation harness and regression tests.

## Repository Layout

```text
backend/
  app/
    api/              FastAPI route modules
    core/             Search, ranking, explanations, and evaluation logic
    data/             Sample corpus and labels
    services/         Application service layer
docs/                 Architecture notes and roadmap
frontend/             Debug UI for comparing ranking strategies
scripts/              Developer and evaluation scripts
tests/                Unit and regression tests
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest tests
uvicorn backend.app.main:app --reload
```

Then open `frontend/index.html` or call the API:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/search?q=neural ranking for legal documents"
```

## API Surface

- `GET /health` returns corpus readiness.
- `GET /search?q=...&strategy=reranked` returns ranked results, facets, metadata, and score explanations.
- `GET /suggest?prefix=rer` returns query suggestions from tags, titles, and vocabulary.
- `GET /facets` returns category, source, and tag counts.
- `GET /evaluate?strategy=reranked&k=10` runs the relevance evaluation set.

Supported ranking strategies:

- `keyword`
- `dense`
- `hybrid`
- `reranked`

## Evaluation

The evaluation set is intentionally small and readable. Each query has labeled relevant documents so ranking changes can be checked quickly during development.

Planned metrics:

- nDCG@10
- MRR
- Recall@K
- Precision@K

The same evaluation code powers both local tests and the API evaluation endpoint.

Run the sample report:

```powershell
python scripts\evaluate.py --strategy reranked --k 10
```

Current local sample metrics for the reranked strategy:

- nDCG@10: 0.976
- MRR: 1.000
- Recall@10: 1.000
- Precision@10: 0.200

Precision@10 is low by design because each sample query only has two labeled relevant documents.

## Production Extension Points

- Replace `DenseIndex` with a Sentence Transformers encoder.
- Replace `BM25Index` and `DenseIndex` storage with OpenSearch or Elasticsearch.
- Persist relevance labels and evaluation history in PostgreSQL.
- Cache normalized hot queries and stable result sets in Redis.
- Add authentication-aware filters before candidate generation for enterprise policy content.
