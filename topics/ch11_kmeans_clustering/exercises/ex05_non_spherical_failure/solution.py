"""
Solution for Exercise 5: Non-Spherical Failure
Chapter 11 - K-Means Clustering
Difficulty: Hard

Fit K-Means with K=2 to the two crescents of ``make_moons`` and show that it
cannot separate them. Two measurements explain why:

* the boundary between two K-Means clusters is a straight line, the
  perpendicular bisector of the segment between the centroids;
* the correct partition has a *higher* inertia than the wrong one, so more
  restarts cannot help: K-Means minimizes the wrong quantity for this shape.

Circles and stretched blobs, and a full-covariance Gaussian mixture (Chapter
12), are run for comparison.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.datasets import make_blobs, make_circles, make_moons  # noqa: E402

from ml_from_scratch import GaussianMixture, KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/non_spherical_failure.png")


def load_datasets(random_state=0):
    """Return ``{name: (X, y)}``: moons (the exercise), circles and stretched blobs."""
    moons = make_moons(n_samples=300, noise=0.05, random_state=random_state)
    circles = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=random_state)
    X, y = make_blobs(n_samples=300, centers=3, random_state=170)
    stretch = np.array([[0.6, -0.6], [-0.4, 0.8]])
    return {"moons": moons, "circles": circles, "stretched blobs": (X @ stretch, y)}


def match_labels(y_true, y_pred):
    """Rename the clusters so that they agree with ``y_true`` as well as possible.

    Cluster numbers are arbitrary. The Hungarian algorithm finds the one-to-one
    renaming with the most matches.
    """
    classes = np.unique(y_true)
    counts = np.array([[np.sum((y_true == c) & (y_pred == k)) for k in classes] for c in classes])
    true_index, cluster_index = linear_sum_assignment(-counts)
    renamed = np.empty_like(y_pred)
    for t, k in zip(true_index, cluster_index):
        renamed[y_pred == classes[k]] = classes[t]
    return renamed


def clustering_accuracy(y_true, y_pred):
    """Fraction of points in the right group, after matching the cluster names."""
    return float(np.mean(match_labels(y_true, y_pred) == y_true))


def partition_inertia(X, labels):
    """Sum of squared distances to the mean of each group of ``labels``."""
    groups = (X[labels == c] for c in np.unique(labels))
    return float(sum(np.sum((g - g.mean(axis=0)) ** 2) for g in groups))


def bisector_labels(X, centers):
    """Side of the perpendicular bisector of two centers: 0 near ``centers[0]``, else 1.

    ``||x - c0|| > ||x - c1||`` rearranges to ``(c1 - c0) . (x - midpoint) > 0``,
    which is linear in ``x``.
    """
    direction = centers[1] - centers[0]
    midpoint = centers.mean(axis=0)
    return ((X - midpoint) @ direction > 0).astype(int)


def compare_models(datasets, random_state=0):
    """Fit both models to every dataset; return ``{name: results}``."""
    results = {}
    for name, (X, y) in datasets.items():
        k = len(np.unique(y))
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        gmm = GaussianMixture(n_components=k, random_state=random_state).fit(X)
        gmm_labels = gmm.predict(X)
        results[name] = {
            "kmeans": kmeans,
            "gmm_labels": gmm_labels,
            "kmeans_accuracy": clustering_accuracy(y, kmeans.labels_),
            "gmm_accuracy": clustering_accuracy(y, gmm_labels),
            "kmeans_inertia": kmeans.inertia_,
            "true_inertia": partition_inertia(X, y),
        }
    return results


def plot_comparison(datasets, results, path=FIGURE_PATH):
    """One row per dataset: true groups, K-Means, Gaussian mixture. Save and return the path."""
    path = Path(path)
    fig, axes = plt.subplots(len(datasets), 3, figsize=(13, 4 * len(datasets)), squeeze=False)
    for row, (name, (X, y)) in zip(axes, datasets.items()):
        res = results[name]
        centers = res["kmeans"].cluster_centers_
        panels = (
            (f"{name}: true groups", y),
            (f"K-Means, accuracy {res['kmeans_accuracy']:.2f}",
             match_labels(y, res["kmeans"].labels_)),
            (f"Gaussian mixture, accuracy {res['gmm_accuracy']:.2f}",
             match_labels(y, res["gmm_labels"])),
        )
        for ax, (title, labels) in zip(row, panels):
            ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", vmax=9, s=12)
            ax.set_title(title)
            ax.set_aspect("equal")
        row[1].scatter(centers[:, 0], centers[:, 1], c="black", marker="x", s=100, linewidths=3)
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(random_state=0):
    print("Exercise 11.5: K-Means on non-spherical clusters")
    datasets = load_datasets(random_state)
    results = compare_models(datasets, random_state)

    print(f"\n{'dataset':<16} {'K-Means acc':>12} {'GMM acc':>9} "
          f"{'K-Means inertia':>16} {'true-group inertia':>19}")
    for name, r in results.items():
        print(f"{name:<16} {r['kmeans_accuracy']:>12.3f} {r['gmm_accuracy']:>9.3f} "
              f"{r['kmeans_inertia']:>16.1f} {r['true_inertia']:>19.1f}")

    X, _ = datasets["moons"]
    model = results["moons"]["kmeans"]
    same = np.array_equal(bisector_labels(X, model.cluster_centers_), model.labels_)
    print(f"\nMoons: clusters are the two sides of one straight line: {same}")
    print(
        "The crescents hook into each other, so no straight line separates them. The true\n"
        "crescents also have the higher inertia, so K-Means prefers the wrong split and\n"
        "restarts cannot fix it. A Gaussian mixture handles stretched blobs, but one ellipse\n"
        "cannot follow a crescent or a ring either."
    )
    print(f"\nPlot saved to {plot_comparison(datasets, results)}")
    return results


if __name__ == "__main__":
    main()
