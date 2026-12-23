"""
Solution for Exercise 6: K-Means Initialization
Chapter 12 - Gaussian Mixture Models
Difficulty: Hard

Compare random and K-Means starts over ten seeds each, on the synthetic data and
on the standardized heart data: iterations, final log-likelihoods, and how many
different ones each method reaches. Then fit only the continuous heart columns and
find the variance that still collapses to ``reg_covar``.

The maintained class calls the option ``init_params``; the starts themselves are
those of the class printed in the chapter.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import GaussianMixture, StandardScaler, load_heart_disease  # noqa: E402
from ml_from_scratch.datasets import HEART_FEATURES  # noqa: E402

FIGURE_PATH = Path("figures/generated/kmeans_initialization_comparison.png")
CONTINUOUS = ("age", "trestbps", "chol", "thalach", "oldpeak")
METHODS = ("random", "kmeans")


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def load_heart(columns=HEART_FEATURES):
    """Return ``(X, scaler)``: the chosen heart columns, standardized, and the scaler."""
    X, _ = load_heart_disease()
    scaler = StandardScaler()
    return scaler.fit_transform(X[:, [HEART_FEATURES.index(c) for c in columns]]), scaler


def make_model(method, n_components, seed):
    """An unfitted mixture that uses the given start and a single run."""
    return GaussianMixture(
        n_components, init_params=method, n_init=1, tol=1e-4, max_iter=500, random_state=seed
    )


def run_starts(X, n_components, seeds=range(10)):
    """Return ``{method: [fitted model for each seed]}``."""
    return {m: [make_model(m, n_components, s).fit(X) for s in seeds] for m in METHODS}


def distinct_values(log_likelihoods, tolerance=0.5):
    """Sorted log-likelihoods with values closer than ``tolerance`` counted once."""
    distinct = []
    for value in sorted(log_likelihoods, reverse=True):
        if not distinct or distinct[-1] - value > tolerance:
            distinct.append(float(value))
    return distinct


def collapsed_variances(model, columns, scaler):
    """List ``(component, column, value in original units, weight)`` of collapsed variances.

    A variance has collapsed when it is within a factor of two of ``reg_covar``. The
    component's mean then is the single value that all of its points share.
    """
    found = []
    original_means = scaler.inverse_transform(model.means_)
    for k, cov in enumerate(model.covariances_):
        for j in np.flatnonzero(np.diag(cov) < 2 * model.reg_covar):
            found.append((k, columns[j], float(original_means[k, j]), float(model.weights_[k])))
    return found


def plot_starts(runs, path=FIGURE_PATH):
    """Iterations against final log-likelihood, one panel per dataset; return the path."""
    path = Path(path)
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.5), squeeze=False)
    for ax, (name, by_method) in zip(axes[0], runs.items()):
        for (method, models), marker in zip(by_method.items(), "o^"):
            ax.scatter([m.n_iter_ for m in models], [m.lower_bound_ for m in models],
                       marker=marker, s=60, alpha=0.6, label=method)
        ax.set_title(name)
        ax.set_xlabel("EM iterations")
        ax.set_ylabel("Final log-likelihood")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.legend()
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_seeds=10):
    print(f"Exercise 12.6: Random vs K-Means starts, n_init=1, {n_seeds} seeds each")
    X_cont, scaler = load_heart(CONTINUOUS)
    datasets = {
        "synthetic, K=3": (make_overlap_data(), 3),
        "heart (13 columns), K=2": (load_heart()[0], 2),
        "heart (5 continuous), K=2": (X_cont, 2),
    }
    runs = {}
    for name, (X, k) in datasets.items():
        runs[name] = run_starts(X, k, range(n_seeds))
        print(f"\n{name}")
        print(f"  {'start':<17} {'iterations':<20} different log-likelihoods")
        for method, models in runs[name].items():
            iterations = [m.n_iter_ for m in models]
            spread = f"{np.mean(iterations):.1f} ({min(iterations)} to {max(iterations)})"
            values = distinct_values([m.lower_bound_ for m in models])
            print(f"  {method:<17} {spread:<20} " + ", ".join(f"{v:.1f}" for v in values))

    best = max(runs["heart (5 continuous), K=2"]["kmeans"], key=lambda m: m.lower_bound_)
    print("\nVariances of the best K-Means start on the continuous columns (standardized)")
    print("  component " + " ".join(f"{c:>9}" for c in CONTINUOUS))
    for i, cov in enumerate(best.covariances_):
        print(f"  {i:<9} " + " ".join(f"{v:>9.2g}" for v in np.diag(cov)))
    collapsed = collapsed_variances(best, CONTINUOUS, scaler)
    for k, column, value, weight in collapsed:
        print(f"  Component {k} collapsed on {column} = {abs(value):.2f}; weight {weight:.3f}")
    oldpeak = load_heart_disease()[0][:, HEART_FEATURES.index("oldpeak")]
    print(f"  Share of rows with oldpeak exactly 0: {np.mean(oldpeak == 0):.3f}")
    print(
        "\nA K-Means start gives the same answer for every seed, but not the best one: on the\n"
        "13 columns the best random starts reach a higher likelihood. A continuous column that\n"
        "repeats one value often enough collapses just like a yes/no column."
    )
    print(f"\nPlot saved to {plot_starts(runs)}")
    return {"runs": runs, "collapsed": collapsed}


if __name__ == "__main__":
    main()
