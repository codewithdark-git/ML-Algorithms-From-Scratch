"""
Starter for Exercise 4: Regularization Sensitivity
Chapter 12 - Gaussian Mixture Models
Difficulty: Medium

Run the mixture with ``reg_covar`` set to 1e-8, 1e-6, 1e-4 and 1e-2 and watch the
numerical stability and the final log-likelihood, above all on data with few
points per cluster. Both datasets are provided; fill in the TODOs.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402

from ml_from_scratch import GaussianMixture  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/reg_covar_sensitivity.png")
REG_VALUES = (1e-8, 1e-6, 1e-4, 1e-2)


def make_clusters(rng, n):
    """``n`` points from each of the chapter's three overlapping Gaussians (provided)."""
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def covariance_health(covariances):
    """Return the smallest eigenvalue and the largest condition number over all components."""
    # TODO: np.linalg.eigvalsh accepts the whole (K, d, d) array
    raise NotImplementedError("TODO: covariance_health")


def sweep(X, reg_values=REG_VALUES, n_components=3, n_init=10, random_state=0):
    """Fit one model per ``reg_covar``; return a list of dicts.

    Each dict holds ``reg_covar``, ``log_likelihood``, ``min_eigenvalue`` and
    ``condition_number``. Use ``init_params="random"``: a K-Means start tends to miss the
    collapsed solutions.
    """
    # TODO
    raise NotImplementedError("TODO: sweep")


def plot_sweeps(sweeps, path=FIGURE_PATH):
    """Plot log-likelihood and smallest eigenvalue against ``reg_covar``; return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_sweeps")


def main():
    datasets = {
        "150 points per cluster": make_clusters(np.random.default_rng(42), 150),
        "5 points per cluster": make_clusters(np.random.default_rng(0), 5),
    }
    print("Data:", {name: X.shape for name, X in datasets.items()})
    try:
        sweeps = {name: sweep(X) for name, X in datasets.items()}
        for name, rows in sweeps.items():
            print(name)
            for row in rows:
                print("  ", row)
        print("Plot saved to", plot_sweeps(sweeps))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
