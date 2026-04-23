# Architecture

## High-Level Flow

```mermaid
flowchart LR
    A["Documents"] --> B["Metadata extraction"]
    B --> C["Lexical index"]
    B --> D["Embedding index"]
    E["Search query"] --> F["Keyword retrieval"]
    E --> G["Semantic retrieval"]
    F --> H["Hybrid merge"]
    G --> H
    H --> I["Reranker"]
    I --> J["Explanations and facets"]
    J --> K["Search API response"]
```

## Retrieval Strategy

The local engine keeps the production architecture visible while remaining simple to run:

- A BM25 index handles exact terms, abbreviations, and domain vocabulary.
- A deterministic dense index approximates semantic matching without requiring a model download.
- Hybrid ranking merges both candidate sets with configurable weights.
- A reranker reorders the top candidates using phrase overlap, field matches, semantic similarity, recency, and source quality.

In production, the deterministic dense encoder can be replaced by Sentence Transformers and the in-memory indexes can be replaced by OpenSearch or Elasticsearch.

## Search Explanations

Each result returns a compact explanation with:

- matched query terms,
- BM25 contribution,
- semantic contribution,
- reranker contribution,
- metadata boosts,
- final score.

The explanation format is designed for a relevance debugging UI where a developer can compare ranking strategies and inspect why a result moved up or down.

## Evaluation Loop

```mermaid
flowchart TB
    A["Labeled query-document pairs"] --> B["Run ranking strategy"]
    B --> C["Compute metrics"]
    C --> D["Compare against baseline"]
    D --> E["Regression test"]
    E --> F["Tune weights and reranker features"]
    F --> B
```

Regression tests protect the most important search behaviors:

- exact domain terms should retrieve matching documents,
- semantic queries should retrieve related documents even without exact wording,
- filters should not leak results outside the requested facet,
- known relevant documents should remain in the top results.
