"""Vectorize text using TF-IDF or sentence-transformer embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import sparse

VectorizerKind = Literal["tfidf", "embedding"]

# TF-IDF stays a sparse CSR matrix; embeddings are a dense array.
Matrix = np.ndarray | sparse.spmatrix


@dataclass
class VectorizationResult:
    matrix: Matrix
    kind: VectorizerKind
    feature_names: list[str] | None = None  # only meaningful for tfidf
    vectorizer: object | None = None         # underlying object (for reuse)


def vectorize(
    texts: Sequence[str],
    kind: VectorizerKind = "tfidf",
    *,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 2,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> VectorizationResult:
    """Convert texts into a 2D numeric matrix.

    - ``tfidf``: sparse TF-IDF as a SciPy CSR matrix. Densifying it costs
      n_docs x max_features floats (600 MB at 15k docs) and slows K-Means,
      silhouette and DBSCAN, which all take sparse input directly.
    - ``embedding``: dense sentence-transformer embeddings.
    """
    if kind == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Clamp min_df for tiny corpora so sklearn does not reject the input
        # (e.g. min_df=2 with a single document).
        if isinstance(min_df, int):
            min_df = max(1, min(min_df, len(texts)))

        vec = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            stop_words="english",
            lowercase=True,
        )
        try:
            X = vec.fit_transform(texts)
        except ValueError as exc:
            if "empty vocabulary" in str(exc):
                raise ValueError(
                    "No usable terms found: the documents contain only stop words."
                ) from exc
            if min_df == 1 or "no terms remain" not in str(exc):
                raise
            # min_df pruned every term (no term repeats); retry keeping all.
            vec = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=1,
                stop_words="english",
                lowercase=True,
            )
            X = vec.fit_transform(texts)
        return VectorizationResult(
            matrix=X.tocsr(),
            kind="tfidf",
            feature_names=list(vec.get_feature_names_out()),
            vectorizer=vec,
        )

    if kind == "embedding":
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise ValueError(
                "The embedding vectorizer needs sentence-transformers: "
                "pip install sentence-transformers"
            ) from exc

        model = SentenceTransformer(embedding_model)
        emb = model.encode(
            list(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return VectorizationResult(
            matrix=np.asarray(emb),
            kind="embedding",
            feature_names=None,
            vectorizer=model,
        )

    raise ValueError(f"Unknown vectorizer kind: {kind!r}")
