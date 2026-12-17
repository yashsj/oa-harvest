"""Claim landscape: project claims into 2D and cluster them by topic.

This is the product differentiator layer on top of synthesis — it's what
turns a per-paper claim table into a cross-paper view: where do papers
agree, where do they only speculate, where is one paper the only source for
a whole topic.

Deliberately lightweight: TF-IDF + SVD instead of a downloaded sentence
embedding model (sentence-transformers/torch). Good enough to reveal topical
structure across a few hundred short claim_texts, with no model download and
no added heavy dependency. Swapping in real sentence embeddings later is a
drop-in replacement for just the vectorization step below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

MIN_CLAIMS_FOR_LANDSCAPE = 4


def compute_landscape(
    claim_ids: list[str], claim_texts: list[str], n_clusters: int | None = None
) -> pd.DataFrame:
    """Return a DataFrame with columns claim_id, x, y, cluster.

    x/y are a 2D TF-IDF+SVD projection of claim_text; cluster is a KMeans
    label (as a string, for discrete coloring) over the same embedding.
    """
    n = len(claim_texts)
    if n == 0:
        return pd.DataFrame(columns=["claim_id", "x", "y", "cluster"])

    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(claim_texts)

    n_components = max(2, min(50, n - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=0)
    reduced = svd.fit_transform(tfidf)

    if reduced.shape[1] < 2:
        xy = np.pad(reduced, ((0, 0), (0, 2 - reduced.shape[1])))
    else:
        xy = reduced[:, :2]

    if n_clusters is None:
        n_clusters = max(2, min(8, n // 4)) if n >= 8 else max(1, min(n, 3))
    n_clusters = max(1, min(n_clusters, n))

    if n_clusters <= 1:
        cluster_labels = np.zeros(n, dtype=int)
    else:
        km = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
        cluster_labels = km.fit_predict(reduced)

    return pd.DataFrame(
        {
            "claim_id": claim_ids,
            "x": xy[:, 0],
            "y": xy[:, 1],
            "cluster": cluster_labels.astype(str),
        }
    )
