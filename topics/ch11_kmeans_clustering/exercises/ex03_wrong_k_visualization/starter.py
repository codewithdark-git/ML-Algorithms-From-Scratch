"""
Starter for Exercise 3: Wrong K Visualization
Chapter 11 - K-Means Clustering
Difficulty: Medium

Fit the four-blob dataset with K=2 and find which true blobs got merged, then
with K=8 and see how each true blob was split. Plot the results and compare
inertia across K. The data helper is provided; fill in the TODOs.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

from ml_from_scratch import KMeans  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/wrong_k_visualization.png")


def make_four_blobs(random_state=0):
    """Return ``(X, y)`` for the chapter's four-blob data (300 points, provided)."""
    from sklearn.datasets import make_blobs

    return make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=random_state)


def fit_kmeans(X, k, n_init=10, random_state=0):
    """Fit and return ``KMeans(n_clusters=k, n_init=n_init, random_state=random_state)``."""
    # TODO
    raise NotImplementedError("TODO: fit_kmeans")


def contingency(y_true, labels):
    """Return the count matrix ``C[i, j]`` = points of true blob ``i`` in cluster ``j``."""
    # TODO
    raise NotImplementedError("TODO: contingency")


def merged_blobs(y_true, labels):
    """Group true blobs by the cluster holding most of their points.

    Return a sorted list of sorted tuples of blob ids, e.g. ``[(0, 1), (2,), (3,)]``.
    """
    # TODO: use contingency(...).argmax(axis=1)
    raise NotImplementedError("TODO: merged_blobs")


def split_counts(y_true, labels, min_fraction=0.1):
    """Return ``{blob: number of clusters holding >= min_fraction of that blob}``."""
    # TODO
    raise NotImplementedError("TODO: split_counts")


def cluster_purity(y_true, labels):
    """Return, for each cluster, the fraction of its points from its majority blob."""
    # TODO
    raise NotImplementedError("TODO: cluster_purity")


def inertia_by_k(X, k_values, n_init=10, random_state=0):
    """Return ``{k: inertia_}`` for each K in ``k_values``."""
    # TODO
    raise NotImplementedError("TODO: inertia_by_k")


def plot_wrong_k(X, models, path=FIGURE_PATH):
    """One scatter panel per ``{k: model}`` with centroids marked; save and return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_wrong_k")


def main(random_state=0):
    X, y = make_four_blobs(random_state=random_state)
    print(f"Data: {len(X)} points in 4 blobs")
    try:
        models = {k: fit_kmeans(X, k, random_state=random_state) for k in (2, 4, 8)}
        print("K=2 merges:", merged_blobs(y, models[2].labels_))
        print("K=8 splits:", split_counts(y, models[8].labels_))
        print("Inertia:", inertia_by_k(X, range(1, 11), random_state=random_state))
        print("Plot saved to", plot_wrong_k(X, models))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
