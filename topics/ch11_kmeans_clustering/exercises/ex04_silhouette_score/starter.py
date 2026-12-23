"""
Starter for Exercise 4: Silhouette Score
Chapter 11 - K-Means Clustering
Difficulty: Medium

Implement the silhouette score with numpy: a(i) is the mean distance from
point i to the other points of its cluster, b(i) the mean distance to the
points of the nearest other cluster, and s(i) = (b(i) - a(i)) / max(a(i), b(i)).
Then plot the average silhouette against K for Iris. Data helpers are provided.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/silhouette_score_analysis.png")
K_VALUES = tuple(range(2, 9))
BLOB_CENTERS = np.array([[-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]])


def load_iris_data():
    """Return the Iris features ``X`` (150 x 4) and species labels ``y`` (provided)."""
    from sklearn.datasets import load_iris

    data = load_iris()
    return data.data.astype(float), data.target


def make_four_blobs(n_per_blob=75, cluster_std=1.0, random_state=0):
    """Return ``(X, y)`` for four isotropic Gaussian blobs (provided)."""
    rng = np.random.default_rng(random_state)
    X = np.vstack([c + cluster_std * rng.standard_normal((n_per_blob, 2)) for c in BLOB_CENTERS])
    y = np.repeat(np.arange(len(BLOB_CENTERS)), n_per_blob)
    order = rng.permutation(len(y))
    return X[order], y[order]


def pairwise_distances(X):
    """Return the Euclidean distance matrix ``D[i, j] = ||x_i - x_j||``."""
    # TODO: vectorize with ||x||^2 + ||y||^2 - 2 x.y; clip negatives before sqrt
    raise NotImplementedError("TODO: pairwise_distances")


def silhouette_samples(X, labels):
    """Return s(i) for every point.

    A point alone in its cluster gets s(i) = 0. Raise ``ValueError`` unless
    2 <= n_clusters <= n_samples - 1.
    """
    # TODO: a(i) must exclude the point itself; b(i) is the minimum over other clusters
    raise NotImplementedError("TODO: silhouette_samples")


def silhouette_score(X, labels):
    """Return the mean of ``silhouette_samples``."""
    # TODO
    raise NotImplementedError("TODO: silhouette_score")


def silhouette_vs_k(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Fit ``KMeans`` for each K; return ``(scores, models)`` dicts keyed by K."""
    # TODO
    raise NotImplementedError("TODO: silhouette_vs_k")


def best_k(scores):
    """Return the K with the highest average silhouette."""
    # TODO
    raise NotImplementedError("TODO: best_k")


def analyze(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Return a dict with ``scores``, ``best_k``, ``labels`` and ``samples`` (s(i) at best K)."""
    # TODO
    raise NotImplementedError("TODO: analyze")


def plot_silhouette_analysis(results, path=FIGURE_PATH):
    """Plot average silhouette vs K (and per-point values at the best K); save, return path."""
    # TODO
    raise NotImplementedError("TODO: plot_silhouette_analysis")


def main(n_init=10, random_state=0):
    X_iris, _ = load_iris_data()
    print(f"Iris: {X_iris.shape}")
    try:
        res = analyze(X_iris, n_init=n_init, random_state=random_state)
        print("Average silhouette by K:", res["scores"])
        print("Best K:", res["best_k"])
        print("Plot saved to", plot_silhouette_analysis({"Iris": res}))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
