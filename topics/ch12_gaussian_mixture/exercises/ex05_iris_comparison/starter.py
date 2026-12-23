"""
Starter for Exercise 5: Iris Comparison
Chapter 12 - Gaussian Mixture Models
Difficulty: Hard

Fit a mixture with three components to Iris, score its labels against the true
species with the Adjusted Rand Index, compare with K-Means, and explain the
difference. The data is loaded for you; fill in the TODOs.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402,F401

from ml_from_scratch import GaussianMixture, KMeans, StandardScaler  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/iris_comparison.png")


def contingency(y_true, labels):
    """Count matrix: rows are species, columns are clusters."""
    # TODO
    raise NotImplementedError("TODO: contingency")


def compare(X, y, random_state=0):
    """Fit both models; return ``kmeans_labels``, ``gmm_labels``, ``kmeans_ari``, ``gmm_ari``."""
    # TODO: KMeans with n_clusters=3, n_init=10; GaussianMixture with n_components=3
    raise NotImplementedError("TODO: compare")


def elongation(X, y):
    """For each species, the ratio of the longest to the shortest standard deviation.

    Round clusters have ratio 1. Use the eigenvalues of ``np.cov(X[y == s].T)``.
    """
    # TODO
    raise NotImplementedError("TODO: elongation")


def plot_iris(X, y, result, path=FIGURE_PATH):
    """Petal length against petal width for species, K-Means and mixture; return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_iris")


def main():
    X, y = load_iris(return_X_y=True)
    print(f"Iris: {X.shape}, {np.bincount(y)} flowers per species")
    try:
        result = compare(X, y)
        print("ARI: K-Means", result["kmeans_ari"], "mixture", result["gmm_ari"])
        print(contingency(y, result["kmeans_labels"]))
        print(contingency(y, result["gmm_labels"]))
        print("Elongation:", elongation(X, y))
        print("Plot saved to", plot_iris(X, y, result))
        # TODO: repeat with StandardScaler().fit_transform(X). Which method changes?
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
