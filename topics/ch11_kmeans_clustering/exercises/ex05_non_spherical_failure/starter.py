"""
Starter for Exercise 5: Non-Spherical Failure
Chapter 11 - K-Means Clustering
Difficulty: Hard

Fit K-Means with K=2 to two interleaved crescents, show that it cannot separate
them, and explain why in terms of geometry. The data is provided; fill in the
functions marked TODO.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402,F401
from sklearn.datasets import make_moons  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/non_spherical_failure.png")


def clustering_accuracy(y_true, y_pred):
    """Fraction of points in the right group, whatever the clusters are called.

    With two clusters, compare ``y_pred`` and ``1 - y_pred`` with ``y_true``. For any K,
    ``scipy.optimize.linear_sum_assignment`` finds the best renaming.
    """
    # TODO
    raise NotImplementedError("TODO: clustering_accuracy")


def partition_inertia(X, labels):
    """Sum of squared distances to the mean of each group of ``labels``."""
    # TODO: compare the value for the true crescents with model.inertia_
    raise NotImplementedError("TODO: partition_inertia")


def bisector_labels(X, centers):
    """0 for points nearer to ``centers[0]``, 1 for points nearer to ``centers[1]``.

    Do not compute distances: show that the rule is linear in ``x`` and use the sign of
    ``(c1 - c0) . (x - midpoint)``.
    """
    # TODO
    raise NotImplementedError("TODO: bisector_labels")


def plot_comparison(X, y_true, model, path=FIGURE_PATH):
    """Plot the true crescents next to the K-Means clusters; save and return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_comparison")


def main(random_state=0):
    X, y = make_moons(n_samples=300, noise=0.05, random_state=random_state)
    model = KMeans(n_clusters=2, n_init=10, random_state=random_state).fit(X)
    print(f"Moons: {X.shape[0]} points; K-Means cluster sizes {np.bincount(model.labels_)}")
    try:
        print("Accuracy:", clustering_accuracy(y, model.labels_))
        print("Inertia: K-Means", model.inertia_, "true crescents", partition_inertia(X, y))
        line = bisector_labels(X, model.cluster_centers_)
        print("Clusters are split by a line:", np.array_equal(line, model.labels_))
        print("Plot saved to", plot_comparison(X, y, model))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
