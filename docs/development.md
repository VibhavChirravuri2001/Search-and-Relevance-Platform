# Development Notes

## Local Commands

```powershell
python -m pip install -e ".[dev]"
pytest tests
python scripts\evaluate.py --strategy reranked --k 10
uvicorn backend.app.main:app --reload
```

## Search Strategies

`keyword` uses only BM25 scores.

`dense` uses deterministic hashed embeddings. This is not meant to replace Sentence Transformers; it keeps the project runnable without model downloads.

`hybrid` normalizes keyword and dense scores and merges them with weighted scoring.

`reranked` starts from hybrid candidates and applies field, phrase, recency, tag, and source quality signals.

## Relevance Tuning Workflow

1. Add or update labels in `backend/app/data/qrels.csv`.
2. Add readable query cases in `backend/app/data/sample_queries.jsonl`.
3. Run `python scripts\evaluate.py --strategy reranked --k 10`.
4. Update ranking weights or features.
5. Run `pytest tests`.

## Production Adapter Plan

The local core intentionally exposes simple boundaries:

- document loading lives in `backend/app/core/corpus.py`,
- lexical retrieval lives in `backend/app/core/bm25.py`,
- dense retrieval lives in `backend/app/core/dense.py`,
- ranking orchestration lives in `backend/app/core/search.py`,
- evaluation lives in `backend/app/core/evaluation.py`.

OpenSearch, Sentence Transformers, PostgreSQL, and Redis can be added behind those boundaries without changing API consumers.
