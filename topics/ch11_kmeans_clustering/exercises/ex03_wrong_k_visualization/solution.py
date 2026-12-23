"""
Solution for Exercise 3: Wrong K Visualization
Chapter 11 - K-Means Clustering
Difficulty: Medium

Fit the four-blob dataset with K=2 and find which true blobs got merged, then
with K=8 and see how each true blob was split. Plot K=2, K=4 and K=8, and show
that inertia keeps falling as K grows, so inertia alone cannot choose K.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/wrong_k_visualization.png")


def make_four_blobs(random_state=0):
    """Return ``(X, y)`` for the chapter's four-blob data (300 points)."""
    from sklearn.datasets import make_blobs

    return make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=random_state)


def fit_kmeans(X, k, n_init=10, random_state=0):
    """Fit and return ``KMeans(n_clusters=k)``."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)


def contingency(y_true, labels):
    """Count matrix ``C[i, j]`` = number of points of true blob ``i`` in cluster ``j``."""
    blobs, clusters = np.unique(y_true), np.unique(labels)
    return np.array([[np.sum((y_true == b) & (labels == c)) for c in clusters] for b in blobs])


def merged_blobs(y_true, labels):
    """Group the true blobs by the cluster that holds most of their points.

    Returns a list of sorted tuples; a tuple with more than one blob is a merge.
    """
    counts = contingency(y_true, labels)
    blobs = np.unique(y_true)
    home = counts.argmax(axis=1)
    groups = [tuple(int(b) for b in blobs[home == j]) for j in np.unique(home)]
    return sorted(groups)


def split_counts(y_true, labels, min_fraction=0.1):
    """For each true blob, the number of clusters holding at least ``min_fraction`` of it."""
    counts = contingency(y_true, labels)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    blobs = np.unique(y_true)
    return {int(b): int(np.sum(fractions[i] >= min_fraction)) for i, b in enumerate(blobs)}


def cluster_purity(y_true, labels):
    """For each cluster, the fraction of its points that come from its majority blob."""
    counts = contingency(y_true, labels)
    return counts.max(axis=0) / counts.sum(axis=0)


def inertia_by_k(X, k_values, n_init=10, random_state=0):
    """Return ``{k: inertia_}`` for each K."""
    return {k: fit_kmeans(X, k, n_init, random_state).inertia_ for k in k_values}


def plot_wrong_k(X, models, path=FIGURE_PATH):
    """Scatter the clustering of each model in ``models`` ({k: KMeans}); save and return path."""
    path = Path(path)
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5))
    for ax, (k, model) in zip(np.atleast_1d(axes), models.items()):
        ax.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="tab10", s=15, alpha=0.8)
        centers = model.cluster_centers_
        ax.scatter(centers[:, 0], centers[:, 1], c="black", marker="x", s=120, linewidths=3)
        ax.set_title(f"K = {k}, inertia = {model.inertia_:.0f}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_aspect("equal")
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(random_state=0):
    X, y = make_four_blobs(random_state=random_state)
    print("Exercise 11.3: Wrong K visualization")
    print(f"Data: {len(X)} points in 4 true blobs")
    models = {k: fit_kmeans(X, k, random_state=random_state) for k in (2, 4, 8)}

    print(f"\nK=2 groups of true blobs (merged when >1): {merged_blobs(y, models[2].labels_)}")
    print(f"K=8 clusters per true blob (>=10% of the blob): {split_counts(y, models[8].labels_)}")
    print(f"K=8 cluster purity: min {cluster_purity(y, models[8].labels_).min():.3f}")

    k_values = list(range(1, 11))
    inertias = inertia_by_k(X, k_values, random_state=random_state)
    print("\nK  inertia")
    for k in k_values:
        print(f"{k:>2} {inertias[k]:>9.1f}")
    print(
        "Inertia keeps falling after K=4: more centroids can only shorten each point's "
        "distance to its nearest centroid, so the lowest possible inertia at K=8 is never above that at K=4."
    )
    print(f"\nPlot saved to {plot_wrong_k(X, models)}")
    return {"models": models, "inertias": inertias, "y": y}


if __name__ == "__main__":
    main()
