"""
Starter for Exercise 6: Outlier Detection
Chapter 11 - K-Means Clustering
Difficulty: Hard

Cluster a dataset with some extreme points placed on purpose, flag the points
whose distance to the nearest centroid is more than 3 standard deviations above
the mean, and measure how well the rule picks out the planted points. The data
is provided; fill in the functions marked TODO.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/outlier_detection.png")


def make_data_with_outliers(n_outliers=20, min_gap=3.0, pad=6.0, random_state=0):
    """Return ``(X, is_outlier)``: four blobs plus ``n_outliers`` far points (provided)."""
    from sklearn.datasets import make_blobs

    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
    rng = np.random.default_rng(random_state)
    low, high = X.min(axis=0) - pad, X.max(axis=0) + pad
    outliers = np.empty((0, 2))
    while len(outliers) < n_outliers:
        point = rng.uniform(low, high)
        if np.linalg.norm(X - point, axis=1).min() > min_gap:
            outliers = np.vstack([outliers, point])
    is_outlier = np.r_[np.zeros(len(X), dtype=bool), np.ones(n_outliers, dtype=bool)]
    return np.vstack([X, outliers]), is_outlier


def nearest_centroid_distance(model, X):
    """Euclidean distance from each point to its nearest centroid."""
    # TODO: model.transform(X) gives the distance to every centroid
    raise NotImplementedError("TODO: nearest_centroid_distance")


def three_sigma_cutoff(distances):
    """Mean plus three standard deviations of the distances."""
    # TODO
    raise NotImplementedError("TODO: three_sigma_cutoff")


def detect_outliers(X, n_clusters=4, random_state=0):
    """Fit K-Means and apply the rule; return ``(flagged, distances, model)``."""
    # TODO
    raise NotImplementedError("TODO: detect_outliers")


def score_flags(flagged, is_outlier):
    """Return a dict with ``flagged`` (count), ``precision``, ``recall`` and ``f1``.

    Return 0 for a ratio whose denominator is 0.
    """
    # TODO
    raise NotImplementedError("TODO: score_flags")


def plot_detection(X, is_outlier, flagged, distances, model, path=FIGURE_PATH):
    """Mark flagged and missed outliers in a scatter plot; save and return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_detection")


def main():
    X, is_outlier = make_data_with_outliers()
    print(f"Data: {len(X)} points, {is_outlier.sum()} of them placed as outliers")
    try:
        flagged, distances, model = detect_outliers(X)
        print("Three-sigma rule:", score_flags(flagged, is_outlier))
        print("Plot saved to", plot_detection(X, is_outlier, flagged, distances, model))
        # TODO: repeat with 2, 5, 10 and 40 outliers. What happens to the recall, and why?
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
