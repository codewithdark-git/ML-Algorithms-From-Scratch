"""
Starter for Exercise 1: K-Means++ vs Random
Chapter 11 - K-Means Clustering
Difficulty: Easy

Run K-Means with ``n_init=1`` twenty times with ``init='random'`` and twenty
times with ``init='kmeans++'`` on the four-blob data, record the final inertia of
each run, and compare the two distributions with a histogram.

Fill in the functions marked TODO; the data helper is done.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

from ml_from_scratch import KMeans  # noqa: E402,F401

FIGURE_PATH = Path("figures/generated/kmeanspp_vs_random.png")
INIT_METHODS = ("random", "kmeans++")


def make_four_blobs(random_state=0):
    """Return ``(X, y)`` for the chapter's four-blob data (300 points, provided)."""
    from sklearn.datasets import make_blobs

    return make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=random_state)


def run_inertias(X, init, n_runs=20, n_clusters=4, seed=0):
    """Fit ``KMeans(init=init, n_init=1, random_state=seed + run)`` ``n_runs`` times.

    Return a 1-D array with the final ``inertia_`` of every run.
    """
    # TODO: loop over runs, fit a fresh KMeans each time, store model.inertia_
    raise NotImplementedError("TODO: run_inertias")


def summarize(inertias, best_inertia):
    """Return a dict with ``mean``, ``std``, ``min``, ``max`` and ``frac_near_best``.

    ``frac_near_best`` is the fraction of runs within 1% of ``best_inertia``.
    """
    # TODO: compute the statistics with numpy
    raise NotImplementedError("TODO: summarize")


def compare_inits(X, n_runs=20, n_clusters=4, seed=0):
    """Return ``(inertias, summaries)``, both dicts keyed by the names in INIT_METHODS.

    Use the lowest inertia seen by either method as ``best_inertia``.
    """
    # TODO: call run_inertias for each method, then summarize each one
    raise NotImplementedError("TODO: compare_inits")


def plot_inertia_histograms(inertias, path=FIGURE_PATH):
    """Overlay one histogram per method (shared bins), save to ``path``, return the path."""
    # TODO: plt.subplots, ax.hist per method, os.makedirs(path.parent), fig.savefig
    raise NotImplementedError("TODO: plot_inertia_histograms")


def main(n_runs=20, seed=0):
    X, _ = make_four_blobs(random_state=seed)
    print(f"Data: {X.shape[0]} points in 4 blobs")
    try:
        inertias, summaries = compare_inits(X, n_runs=n_runs, seed=seed)
        for method, s in summaries.items():
            print(method, s)
        print("Histogram saved to", plot_inertia_histograms(inertias))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
