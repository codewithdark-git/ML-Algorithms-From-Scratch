"""
Starter for Exercise 3: Outlier Robustness
Chapter 9 - Support Vector Machines
Difficulty: Medium

Move 5% of the points from one class into the other class's region, train SVMs
with C in {0.1, 1, 100}, plot the boundaries and decide which C is most robust.
Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import KernelSVM  # noqa: F401

FIGURE_PATH = "figures/generated/outlier_robustness.png"
C_VALUES = (0.1, 1.0, 100.0)
CENTERS = np.array([[-2.5, 0.0], [2.5, 0.0]])


def make_clusters(n_samples: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two unit-variance Gaussian clusters, 5 standard deviations apart (provided)."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_samples // 2)
    return CENTERS[y] + rng.normal(size=(len(y), 2)), y


def add_outliers(
    X: np.ndarray, y: np.ndarray, fraction: float = 0.05, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Move ``fraction`` of all points from class 0 into class 1's region.

    Return the new X and a boolean mask of the moved points. Keep the labels.
    """
    # TODO: pick rows of class 0 with a seeded generator, copy X, and overwrite
    # those rows with random points around CENTERS[1].
    raise NotImplementedError("TODO: implement add_outliers")


def outlier_experiment(seed: int = 0, C_values=C_VALUES, gamma: float = 0.5) -> list[dict]:
    """Train on data with outliers, score on clean data.

    Return one dict per C with keys ``C``, ``model``, ``X``, ``y``, ``is_outlier``,
    ``clean_test_acc``, ``outliers_fitted`` and ``n_sv``.
    """
    # TODO: KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation")
    raise NotImplementedError("TODO: implement outlier_experiment")


def plot_boundaries(results: list[dict], path: str = FIGURE_PATH) -> str:
    """One panel per C with the outliers marked; save to ``path`` and return it."""
    # TODO
    raise NotImplementedError("TODO: implement plot_boundaries")


def main() -> None:
    X, y = make_clusters()
    print(f"Clean clusters: {len(X)} points, class counts {np.bincount(y)}")
    try:
        results = outlier_experiment()
        for r in results:
            print(f"C={r['C']:g}: clean test accuracy {r['clean_test_acc']:.3f}, "
                  f"{r['outliers_fitted']} outliers fitted")
        print("Saved", plot_boundaries(results))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
