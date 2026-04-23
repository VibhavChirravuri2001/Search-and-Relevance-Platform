from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    title: str
    body: str
    category: str
    source: str
    published_at: date
    tags: list[str]
    metadata: dict[str, Any]


class ScoreBreakdownOut(BaseModel):
    bm25: float
    dense: float
    hybrid: float
    reranker: float
    final: float


class ResultExplanationOut(BaseModel):
    matched_terms: list[str]
    title_matches: list[str]
    tag_matches: list[str]
    reasons: list[str]
    score_breakdown: ScoreBreakdownOut


class SearchResultOut(BaseModel):
    rank: int
    score: float
    document: DocumentOut
    explanation: ResultExplanationOut


class SearchResponseOut(BaseModel):
    query: str
    strategy: str
    total_candidates: int
    results: list[SearchResultOut]
    facets: dict[str, dict[str, int]]


class SuggestResponseOut(BaseModel):
    prefix: str
    suggestions: list[str]


class FacetsResponseOut(BaseModel):
    facets: dict[str, dict[str, int]]


class EvaluationResponseOut(BaseModel):
    strategy: str
    k: int
    metrics: dict[str, float]
    queries: list[dict[str, Any]]


class HealthResponseOut(BaseModel):
    status: str = "ok"
    documents: int = Field(ge=0)
