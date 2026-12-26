"""End-to-end pipeline: load -> vectorize -> cluster -> summarize."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import sparse

from .clustering import (
    ClusterResult,
    run_dbscan,
    run_kmeans,
    suggest_kmeans_k,
)
from .loader import TextDocument
from .summarize import ClusterSummary, summarize_clusters
from .vectorizer import Matrix, VectorizationResult, VectorizerKind, vectorize


@dataclass
class PipelineConfig:
    """Configuration for the clustering pipeline."""
    vectorizer: VectorizerKind = "tfidf"
    algorithm: str = "kmeans"          # "kmeans" or "dbscan"
    n_clusters: int | None = None      # None => auto-suggest for kmeans
    auto_k_range: tuple[int, int] = (2, 10)
    dbscan_eps: float = 0.5
    dbscan_min_samples: int = 5
    dbscan_metric: str = "cosine"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_keywords: int = 10
    n_exemplars: int = 3


@dataclass
class PipelineResult:
    """Result of the clustering pipeline."""
    documents: list[TextDocument]
    vectorization: VectorizationResult
    clustering: ClusterResult
    summaries: list[ClusterSummary]
    config: PipelineConfig = field(default_factory=PipelineConfig)


def _rows_with_terms(X: Matrix) -> np.ndarray:
    """Indices of the documents that have at least one non-zero feature."""
    if sparse.issparse(X):
        return np.flatnonzero(X.getnnz(axis=1))
    return np.flatnonzero(np.any(X, axis=1))


def run_pipeline(
    documents: Sequence[TextDocument],
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Run the full clustering pipeline on the given documents.

    Documents that share no vocabulary with the rest get an all-zero TF-IDF
    vector. They say nothing about each other, but being identical they would
    form one large "perfect" cluster and inflate the silhouette, so they are
    left out of the clustering and labelled -1 (noise).
    """
    if not documents:
        raise ValueError("No documents to cluster.")
    cfg = config or PipelineConfig()
    texts = [d.text for d in documents]
    ids = [d.id for d in documents]

    vec = vectorize(
        texts,
        kind=cfg.vectorizer,
        embedding_model=cfg.embedding_model,
    )
    rows = _rows_with_terms(vec.matrix)
    if len(rows) == 0:
        raise ValueError("No usable terms found in the documents.")
    X: Matrix = vec.matrix[rows]

    if cfg.algorithm == "kmeans":
        if cfg.n_clusters is not None and cfg.n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        k = cfg.n_clusters if cfg.n_clusters is not None else suggest_kmeans_k(
            X, *cfg.auto_k_range)
        # K-Means cannot form more clusters than there are samples.
        k = min(k, X.shape[0])
        clustering = run_kmeans(X, n_clusters=k)
    elif cfg.algorithm == "dbscan":
        clustering = run_dbscan(
            X,
            eps=cfg.dbscan_eps,
            min_samples=cfg.dbscan_min_samples,
            metric=cfg.dbscan_metric,
        )
    else:
        raise ValueError(f"Unknown algorithm: {cfg.algorithm!r}")

    if len(rows) < len(documents):
        labels = np.full(len(documents), -1, dtype=int)
        labels[rows] = clustering.labels
        clustering.labels = labels
        clustering.n_noise = int((labels == -1).sum())

    summaries = summarize_clusters(
        texts, ids, vec, clustering,
        top_keywords=cfg.top_keywords,
        n_exemplars=cfg.n_exemplars,
    )
    return PipelineResult(
        documents=list(documents),
        vectorization=vec,
        clustering=clustering,
        summaries=summaries,
        config=cfg,
    )
