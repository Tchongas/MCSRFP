"""M0 baseline (SPEC 9.1): standardized hand-crafted features -> PCA -> LDA with the
player identities as classes. The LDA projection is the embedding; scoring is cosine
similarity against gallery centroids. No neural network — this is the smoke test the
TCN must beat.

`random_labels` arm: fit the same pipeline on permuted identities; rank-1 must be near
zero and EER near 50% or something leaks.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BaselineEmbedding:
    """StandardScaler -> PCA -> LDA pipeline. transform() gives the embedding."""

    def __init__(self, n_pca: int = 64, seed: int = 42):
        self.n_pca = n_pca
        self.seed = seed
        self.pipeline_: Pipeline | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineEmbedding":
        X = np.asarray(X, dtype=np.float64)
        # features that are constant or non-finite on train carry no signal
        std = np.nanstd(X, axis=0)
        self.keep_ = np.isfinite(std) & (std > 0)
        X = np.where(np.isfinite(X), X, 0.0)[:, self.keep_]
        n_pca = int(min(self.n_pca, X.shape[1], max(1, len(X) - 1)))
        self.pipeline_ = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_pca, random_state=self.seed)),
            ("lda", LinearDiscriminantAnalysis(solver="svd")),
        ])
        self.pipeline_.fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, 0.0)[:, self.keep_]
        return self.pipeline_.transform(X)


def train_baseline(X_train: np.ndarray, y_train: np.ndarray, *,
                   random_labels: bool = False, seed: int = 42) -> BaselineEmbedding:
    y = np.asarray(y_train)
    if random_labels:
        rng = np.random.default_rng(seed)
        y = y[rng.permutation(len(y))]
    return BaselineEmbedding(seed=seed).fit(X_train, y)
