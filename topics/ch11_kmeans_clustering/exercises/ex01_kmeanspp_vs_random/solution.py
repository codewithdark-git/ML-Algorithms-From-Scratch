"""
Solution for Exercise 1: K-Means++ vs Random
Chapter 11 - K-Means Clustering
Difficulty: Easy

Run K-Means with ``n_init=1`` twenty times with random initialization and
twenty times with K-Means++ on the four-blob dataset of the chapter, record the
final inertia of every run, and compare the two distributions with a histogram.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/kmeanspp_vs_random.png")
INIT_METHODS = ("random", "kmeans++")
# When two starting centroids land in the same blob, Lloyd's algorithm can end in
# a local minimum: two centroids share that blob and another one covers two blobs.


def make_four_blobs(random_state=0):
    """Return ``(X, y)`` for the chapter's four-blob data (300 points)."""
    from sklearn.datasets import make_blobs

    return make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=random_state)


def run_inertias(X, init, n_runs=20, n_clusters=4, seed=0):
    """Fit ``KMeans(init=init, n_init=1)`` ``n_runs`` times; return the final inertias.

    Run ``r`` uses ``random_state=seed + r`` so the experiment is reproducible.
    """
    inertias = np.empty(n_runs)
    for run in range(n_runs):
        model = KMeans(n_clusters=n_clusters, init=init, n_init=1, random_state=seed + run)
        model.fit(X)
        inertias[run] = model.inertia_
    return inertias


def summarize(inertias, best_inertia):
    """Summary statistics of a set of inertias.

    ``frac_near_best`` is the fraction of runs within 1% of ``best_inertia``
    (the lowest inertia seen by any method), i.e. runs that found the good
    solution rather than a local minimum.
    """
    inertias = np.asarray(inertias, dtype=float)
    return {
        "mean": float(inertias.mean()),
        "std": float(inertias.std()),
        "min": float(inertias.min()),
        "max": float(inertias.max()),
        "frac_near_best": float(np.mean(inertias <= 1.01 * best_inertia)),
    }


def compare_inits(X, n_runs=20, n_clusters=4, seed=0):
    """Return ``(inertias, summaries)``, both dicts keyed by init method."""
    inertias = {m: run_inertias(X, m, n_runs, n_clusters, seed) for m in INIT_METHODS}
    best = min(v.min() for v in inertias.values())
    summaries = {m: summarize(v, best) for m, v in inertias.items()}
    return inertias, summaries


def plot_inertia_histograms(inertias, path=FIGURE_PATH):
    """Overlay the inertia histograms of each init method and save the figure."""
    path = Path(path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    all_values = np.concatenate(list(inertias.values()))
    bins = np.linspace(all_values.min(), all_values.max(), 21)
    for method, values in inertias.items():
        ax.hist(values, bins=bins, alpha=0.6, edgecolor="black", label=method)
    ax.set_xlabel("Final inertia")
    ax.set_ylabel("Number of runs")
    ax.set_title(f"K-Means inertia over {len(all_values) // len(inertias)} runs (n_init=1)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(n_runs=20, seed=0):
    X, _ = make_four_blobs(random_state=seed)
    print("Exercise 11.1: K-Means++ vs random initialization")
    print(f"Data: {X.shape[0]} points, 4 blobs; {n_runs} runs per method, n_init=1")
    inertias, summaries = compare_inits(X, n_runs=n_runs, seed=seed)

    print(f"\n{'init':<10} {'mean':>10} {'std':>10} {'min':>10} {'max':>10} {'near best':>10}")
    for method, s in summaries.items():
        print(
            f"{method:<10} {s['mean']:>10.1f} {s['std']:>10.1f} {s['min']:>10.1f} "
            f"{s['max']:>10.1f} {s['frac_near_best']:>10.0%}"
        )

    path = plot_inertia_histograms(inertias)
    print(f"\nHistogram saved to {path}")
    more_consistent = min(summaries, key=lambda m: summaries[m]["std"])
    print(f"More consistent (smaller inertia std): {more_consistent}")
    return summaries


if __name__ == "__main__":
    main()
