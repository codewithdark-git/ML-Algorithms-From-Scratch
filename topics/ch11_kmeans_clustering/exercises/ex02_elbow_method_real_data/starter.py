"""
Starter for Exercise 2: Elbow Method on Real Data
Chapter 11 - K-Means Clustering
Difficulty: Easy

Apply the elbow method to Iris (unscaled) and to the standardized heart disease
features: fit ``KMeans`` for K = 1..10, plot inertia against K and find the elbow. The data loaders are provided; fill in the functions marked TODO.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

from ml_from_scratch import KMeans, StandardScaler, silhouette_score  # noqa: E402,F401
from ml_from_scratch.datasets import load_heart_disease  # noqa: E402

FIGURE_PATH = Path("figures/generated/elbow_method_real_data.png")
K_VALUES = tuple(range(1, 11))


def load_iris_data():
    """Return the Iris features ``X`` (150 x 4) and species labels ``y`` (provided)."""
    from sklearn.datasets import load_iris

    data = load_iris()
    return data.data.astype(float), data.target


def load_heart_data():
    """Return the standardized heart features (1,025 x 13), as in the chapter (provided)."""
    X, _ = load_heart_disease()  # the labels play no part in the elbow method
    return StandardScaler().fit_transform(X)


def inertia_curve(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Fit ``KMeans(n_clusters=k, n_init=n_init, random_state=random_state)`` for each K.

    Return ``(inertias, models)`` with ``inertias`` as a numpy array.
    """
    # TODO
    raise NotImplementedError("TODO: inertia_curve")


def find_elbow(inertias, k_values=K_VALUES):
    """Return the K with the largest second difference ``I(k-1) - 2 I(k) + I(k+1)``.

    Raise ``ValueError`` if fewer than three inertias are given.
    """
    # TODO
    raise NotImplementedError("TODO: find_elbow")


def best_silhouette_k(X, models, k_values=K_VALUES):
    """Return ``(best_k, scores)`` with ``scores[k] = silhouette_score(X, labels)`` for K >= 2."""
    # TODO
    raise NotImplementedError("TODO: best_silhouette_k")


def analyze_dataset(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Return a dict with ``inertias``, ``elbow_k``, ``silhouette_k`` and ``silhouette``."""
    # TODO: call inertia_curve, find_elbow and best_silhouette_k
    raise NotImplementedError("TODO: analyze_dataset")


def plot_elbow_curves(results, k_values=K_VALUES, path=FIGURE_PATH):
    """One inertia-vs-K panel per dataset with the elbow marked; save and return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_elbow_curves")


def main(n_init=10, random_state=0):
    X_iris, _ = load_iris_data()
    X_heart = load_heart_data()
    print(f"Iris: {X_iris.shape}, heart disease: {X_heart.shape}")
    try:
        results = {
            "Iris": analyze_dataset(X_iris, n_init=n_init, random_state=random_state),
            "Heart disease": analyze_dataset(X_heart, n_init=n_init, random_state=random_state),
        }
        for name, res in results.items():
            print(name, "elbow K =", res["elbow_k"], "silhouette K =", res["silhouette_k"])
        print("Plot saved to", plot_elbow_curves(results))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
