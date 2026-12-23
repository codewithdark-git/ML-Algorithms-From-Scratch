"""
Starter for Exercise 6: K-Means Initialization
Chapter 12 - Gaussian Mixture Models
Difficulty: Hard

Compare ``init='random'`` with ``init='kmeans'`` (called ``init_params`` in the
maintained class) over ten seeds, on the synthetic and the heart data. Then look
for a collapsed variance among the continuous heart columns. The data loaders are
provided; fill in the TODOs.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402

from ml_from_scratch import (  # noqa: E402
    GaussianMixture,  # noqa: F401
    StandardScaler,
    load_heart_disease,
)
from ml_from_scratch.datasets import HEART_FEATURES  # noqa: E402

FIGURE_PATH = Path("figures/generated/kmeans_initialization_comparison.png")
CONTINUOUS = ("age", "trestbps", "chol", "thalach", "oldpeak")
METHODS = ("random", "kmeans")


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each (provided)."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def load_heart(columns=HEART_FEATURES):
    """Return ``(X, scaler)``: chosen heart columns, standardized, and the scaler (provided)."""
    X, _ = load_heart_disease()
    scaler = StandardScaler()
    return scaler.fit_transform(X[:, [HEART_FEATURES.index(c) for c in columns]]), scaler


def run_starts(X, n_components, seeds=range(10)):
    """Return ``{method: [fitted model for each seed]}`` with ``n_init=1`` and ``tol=1e-4``."""
    # TODO: GaussianMixture(n_components, init_params=method, random_state=seed, ...)
    raise NotImplementedError("TODO: run_starts")


def distinct_values(log_likelihoods, tolerance=0.5):
    """Sorted log-likelihoods with values closer than ``tolerance`` counted once."""
    # TODO
    raise NotImplementedError("TODO: distinct_values")


def collapsed_variances(model, columns, scaler):
    """List ``(component, column, value in original units, weight)`` of collapsed variances.

    Look at ``np.diag(cov)`` of each component. ``scaler.inverse_transform(model.means_)``
    gives the value that the component sits on.
    """
    # TODO
    raise NotImplementedError("TODO: collapsed_variances")


def plot_starts(runs, path=FIGURE_PATH):
    """Plot iterations against final log-likelihood for each start; return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_starts")


def main():
    X_cont, scaler = load_heart(CONTINUOUS)
    datasets = {
        "synthetic": (make_overlap_data(), 3),
        "heart": (load_heart()[0], 2),
        "heart, continuous": (X_cont, 2),
    }
    print("Data:", {name: X.shape for name, (X, _) in datasets.items()})
    try:
        runs = {name: run_starts(X, k) for name, (X, k) in datasets.items()}
        for name, by_method in runs.items():
            for method, models in by_method.items():
                values = distinct_values([m.lower_bound_ for m in models])
                print(name, method, "iterations", [m.n_iter_ for m in models], "values", values)
        print(collapsed_variances(runs["heart, continuous"]["kmeans"][0], CONTINUOUS, scaler))
        print("Plot saved to", plot_starts(runs))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
