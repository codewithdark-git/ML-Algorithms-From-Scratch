"""
Solution for Exercise 3: Outlier Robustness
Chapter 9 - Support Vector Machines
Difficulty: Medium

Two well-separated clusters, with 5% of all points moved from class 0 into the
region of class 1. Train RBF SVMs with C in {0.1, 1, 100} and measure each on
clean test data: the C that ignores the outliers keeps its accuracy there.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/outlier_robustness.png"
C_VALUES = (0.1, 1.0, 100.0)
CENTERS = np.array([[-2.5, 0.0], [2.5, 0.0]])


def make_clusters(n_samples: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two unit-variance Gaussian clusters, 5 standard deviations apart."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_samples // 2)
    return CENTERS[y] + rng.normal(size=(len(y), 2)), y


def add_outliers(
    X: np.ndarray, y: np.ndarray, fraction: float = 0.05, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Move ``fraction`` of all points from class 0 to random places in class 1's region.

    Returns the new X and a boolean mask that marks the moved points. The labels
    stay as they were, which is what makes the moved points outliers.
    """
    rng = np.random.default_rng(seed + 10_000)
    moved = rng.choice(np.flatnonzero(y == 0), size=int(round(fraction * len(y))), replace=False)
    X = X.copy()
    X[moved] = CENTERS[1] + rng.uniform([-1.5, -2.0], [1.5, 2.0], size=(len(moved), 2))
    mask = np.zeros(len(y), dtype=bool)
    mask[moved] = True
    return X, mask


def outlier_experiment(seed: int = 0, C_values=C_VALUES, gamma: float = 0.5) -> list[dict]:
    """Train on data with outliers; score on 1,000 clean points and on the outliers."""
    X_clean, y = make_clusters(seed=seed)
    X, is_outlier = add_outliers(X_clean, y, seed=seed)
    X_test, y_test = make_clusters(1000, seed=seed + 1000)
    results = []
    for C in C_values:
        model = KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation").fit(X, y)
        chased = model.predict(X[is_outlier]) == y[is_outlier]
        results.append({
            "C": C,
            "model": model,
            "X": X,
            "y": y,
            "is_outlier": is_outlier,
            "clean_test_acc": model.score(X_test, y_test),
            "outliers_fitted": int(chased.sum()),
            "n_sv": len(model.support_),
        })
    return results


def plot_boundaries(results: list[dict], path: str = FIGURE_PATH) -> str:
    """One panel per C, with the outliers drawn as stars."""
    xx, yy = np.meshgrid(np.linspace(-5.5, 5.5, 160), np.linspace(-3.5, 3.5, 120))
    points = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, r in zip(np.atleast_1d(axes), results):
        zz = r["model"].decision_function(points).reshape(xx.shape)
        ax.contourf(xx, yy, zz > 0, alpha=0.2, cmap="coolwarm")
        ax.contour(xx, yy, zz, levels=[0], colors="k")
        X, y, out = r["X"], r["y"], r["is_outlier"]
        ax.scatter(X[~out, 0], X[~out, 1], c=y[~out], cmap="coolwarm", s=12)
        ax.scatter(X[out, 0], X[out, 1], marker="*", s=90, color="gold", edgecolors="k")
        ax.set_title(f"C = {r['C']:g}: clean test acc {r['clean_test_acc']:.3f}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_repeats: int = 5) -> list[list[dict]]:
    runs = [outlier_experiment(seed) for seed in range(n_repeats)]
    n_outliers = int(runs[0][0]["is_outlier"].sum())
    print(f"200 training points with {n_outliers} outliers, 1,000 clean test points, "
          f"mean of {n_repeats} datasets")
    print(f"{'C':>6} {'clean test acc':>14} {'outliers fitted':>15} {'SVs':>6}")
    means = []
    for k, C in enumerate(C_VALUES):
        acc, fitted, n_sv = (
            float(np.mean([run[k][key] for run in runs]))
            for key in ("clean_test_acc", "outliers_fitted", "n_sv")
        )
        means.append(acc)
        print(f"{C:>6g} {acc:>14.4f} {fitted:>15.1f} {n_sv:>6.1f}")
    print(f"\nLeast robust: C = {C_VALUES[int(np.argmin(means))]:g}. A large C makes every")
    print("violation expensive, so the boundary bends into the other class to reach outliers.")
    print("The two small values both ignore the outliers; their accuracies are nearly equal.")
    print(f"Saved {plot_boundaries(runs[0])}")
    return runs


if __name__ == "__main__":
    main()
