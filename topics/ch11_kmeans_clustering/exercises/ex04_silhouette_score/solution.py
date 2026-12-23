"""
Solution for Exercise 4: Silhouette Score
Chapter 11 - K-Means Clustering
Difficulty: Medium

Implement the silhouette score with numpy. For each point i, a(i) is the mean
distance to the other points of its cluster and b(i) the mean distance to the
points of the nearest other cluster; s(i) = (b(i) - a(i)) / max(a(i), b(i)).
Average s(i) over all points, then plot the average silhouette against K for
the Iris dataset (and, as a control, four well-separated blobs).
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/silhouette_score_analysis.png")
K_VALUES = tuple(range(2, 9))
BLOB_CENTERS = np.array([[-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]])


def load_iris_data():
    """Return the Iris features ``X`` (150 x 4) and species labels ``y``."""
    from sklearn.datasets import load_iris

    data = load_iris()
    return data.data.astype(float), data.target


def make_four_blobs(n_per_blob=75, cluster_std=1.0, random_state=0):
    """Return ``(X, y)`` for four isotropic Gaussian blobs (rows shuffled together)."""
    rng = np.random.default_rng(random_state)
    X = np.vstack([c + cluster_std * rng.standard_normal((n_per_blob, 2)) for c in BLOB_CENTERS])
    y = np.repeat(np.arange(len(BLOB_CENTERS)), n_per_blob)
    order = rng.permutation(len(y))
    return X[order], y[order]


def pairwise_distances(X):
    """Euclidean distance matrix ``D[i, j] = ||x_i - x_j||``."""
    X = np.asarray(X, dtype=float)
    sq = np.sum(X**2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * X @ X.T
    np.maximum(d2, 0.0, out=d2)  # round-off can make tiny distances negative
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def silhouette_samples(X, labels):
    """Silhouette value s(i) of every point.

    A point alone in its cluster gets s(i) = 0 (Rousseeuw's convention, also
    used by scikit-learn), because a(i) is undefined for it.
    """
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    if not 2 <= len(clusters) <= len(labels) - 1:
        raise ValueError("silhouette needs 2 <= n_clusters <= n_samples - 1")
    D = pairwise_distances(X)
    masks = labels[None, :] == clusters[:, None]  # (n_clusters, n_samples)
    sizes = masks.sum(axis=1)
    # Sum of distances from every point to every cluster: (n_samples, n_clusters).
    sums = D @ masks.T.astype(float)
    own = np.searchsorted(clusters, labels)
    idx = np.arange(len(labels))
    own_size = sizes[own]
    # a(i): exclude the point itself (distance 0) from its own cluster's mean.
    a = np.where(own_size > 1, sums[idx, own] / np.maximum(own_size - 1, 1), 0.0)
    means = sums / sizes[None, :]
    means[idx, own] = np.inf
    b = means.min(axis=1)
    s = (b - a) / np.maximum(a, b)
    return np.where(own_size > 1, s, 0.0)


def silhouette_score(X, labels):
    """Mean silhouette value over all points (higher is better, range [-1, 1])."""
    return float(np.mean(silhouette_samples(X, labels)))


def silhouette_vs_k(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Fit ``KMeans`` for each K; return ``(scores, models)`` dicts keyed by K."""
    scores, models = {}, {}
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)
        models[k] = model
        scores[k] = silhouette_score(X, model.labels_)
    return scores, models


def best_k(scores):
    """K with the highest average silhouette."""
    return max(scores, key=scores.get)


def plot_silhouette_analysis(results, path=FIGURE_PATH):
    """Average silhouette vs K per dataset, plus a per-point plot for the best K."""
    path = Path(path)
    fig, axes = plt.subplots(2, len(results), figsize=(6 * len(results), 9), squeeze=False)
    for col, (name, res) in enumerate(results.items()):
        scores, k_best = res["scores"], res["best_k"]
        ax = axes[0, col]
        ax.plot(list(scores), list(scores.values()), "o-", linewidth=2)
        ax.axvline(k_best, color="red", linestyle="--", label=f"best K={k_best}")
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel("Average silhouette")
        ax.set_title(name)
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, col]
        s, labels = res["samples"], res["labels"]
        y_lower = 0
        for c in np.unique(labels):
            vals = np.sort(s[labels == c])
            ax.fill_betweenx(np.arange(y_lower, y_lower + len(vals)), 0, vals, alpha=0.7)
            y_lower += len(vals) + 5
        ax.axvline(scores[k_best], color="red", linestyle="--")
        ax.set_xlabel("Silhouette value s(i)")
        ax.set_ylabel("Points, grouped by cluster")
        ax.set_title(f"{name}: K={k_best}")
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def analyze(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Silhouette sweep for one dataset."""
    scores, models = silhouette_vs_k(X, k_values, n_init, random_state)
    k = best_k(scores)
    labels = models[k].labels_
    return {"scores": scores, "best_k": k, "labels": labels,
            "samples": silhouette_samples(X, labels)}


def main(n_init=10, random_state=0):
    X_iris, _ = load_iris_data()
    X_blobs, _ = make_four_blobs(random_state=random_state)
    print("Exercise 11.4: Silhouette score")
    results = {
        "Iris (raw features)": analyze(X_iris, n_init=n_init, random_state=random_state),
        "Four blobs (control)": analyze(X_blobs, n_init=n_init, random_state=random_state),
    }
    for name, res in results.items():
        print(f"\n{name}")
        for k, s in res["scores"].items():
            print(f"  K={k}: average silhouette = {s:.4f}")
        negative = int(np.sum(res["samples"] < 0))
        print(f"  Best K = {res['best_k']}; points with s(i) < 0 at that K: {negative}")
    print(f"\nPlot saved to {plot_silhouette_analysis(results)}")
    return results


if __name__ == "__main__":
    main()
