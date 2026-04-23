from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.schemas import (
    EvaluationResponseOut,
    FacetsResponseOut,
    HealthResponseOut,
    SearchResponseOut,
    SuggestResponseOut,
)
from backend.app.core.models import SearchFilters
from backend.app.services.search_service import SearchService


app = FastAPI(
    title="Search and Relevance Platform",
    description="Keyword, semantic, hybrid, reranked, and explainable domain search.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = SearchService.from_default_corpus()


@app.get("/health", response_model=HealthResponseOut)
def health() -> dict:
    return {"status": "ok", "documents": len(service.documents)}


@app.get("/search", response_model=SearchResponseOut)
def search(
    q: str = Query(..., min_length=1, max_length=240),
    strategy: str = Query("reranked", pattern="^(keyword|dense|hybrid|reranked)$"),
    limit: int = Query(10, ge=1, le=50),
    category: str | None = None,
    source: str | None = None,
    after: date | None = None,
    before: date | None = None,
    tag: list[str] = Query(default=[]),
) -> dict:
    filters = SearchFilters(category=category, source=source, after=after, before=before, tags=tuple(tag))
    try:
        return service.search(q, strategy=strategy, filters=filters, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/suggest", response_model=SuggestResponseOut)
def suggest(
    prefix: str = Query(..., min_length=1, max_length=64),
    limit: int = Query(8, ge=1, le=20),
) -> dict:
    return {"prefix": prefix, "suggestions": service.suggestions(prefix, limit=limit)}


@app.get("/facets", response_model=FacetsResponseOut)
def facets(
    category: str | None = None,
    source: str | None = None,
    after: date | None = None,
    before: date | None = None,
    tag: list[str] = Query(default=[]),
) -> dict:
    filters = SearchFilters(category=category, source=source, after=after, before=before, tags=tuple(tag))
    return {"facets": service.facets(filters)}


@app.get("/evaluate", response_model=EvaluationResponseOut)
def evaluate(
    strategy: str = Query("reranked", pattern="^(keyword|dense|hybrid|reranked)$"),
    k: int = Query(10, ge=1, le=50),
) -> dict:
    try:
        return service.evaluate(strategy=strategy, k=k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
