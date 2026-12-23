"""
Starter for Exercise 6: Nonlinear Boundary
Chapter 10 - Decision Trees
Difficulty: Hard

Points inside a circle are class 1, points outside are class 0. Count how many
splits a tree needs to approximate the circle, and compare a shallow tree
(depth 3) with a deep one (depth 8). Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import DecisionTreeClassifier  # noqa: F401

FIGURE_PATH = "figures/generated/circle_boundary_depths.png"
RADIUS = 1.0
EXTENT = 1.6


def make_circle_data(
    n_samples: int = 400, radius: float = RADIUS, extent: float = EXTENT, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points in [-extent, extent]^2; class 1 inside the circle of ``radius``."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-extent, extent, size=(n_samples, 2))
    y = (np.sum(X**2, axis=1) < radius**2).astype(int)
    return X, y


def count_splits(node) -> int:
    """Number of internal (split) nodes below and including ``node``."""
    # TODO: a leaf (node.is_leaf()) has none; otherwise 1 + both children.
    raise NotImplementedError("TODO: implement count_splits")


def count_leaves(node) -> int:
    """Number of leaves."""
    # TODO
    raise NotImplementedError("TODO: implement count_leaves")


def grid(extent: float = EXTENT, n: int = 150) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regular n x n grid over the square; returns xx, yy and the stacked points."""
    xs = np.linspace(-extent, extent, n)
    xx, yy = np.meshgrid(xs, xs)
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def area_error(model, radius: float = RADIUS, extent: float = EXTENT, n: int = 150) -> float:
    """Fraction of the square where the tree disagrees with the true circle."""
    # TODO: compare model.predict on the grid points with the true labels.
    raise NotImplementedError("TODO: implement area_error")


def fit_depths(X_train, y_train, X_test, y_test, depths=(3, 8)) -> list[dict]:
    """Fit one tree per depth.

    Return dicts with keys ``depth``, ``model``, ``splits``, ``leaves``,
    ``test_acc`` and ``area_error``.
    """
    # TODO: DecisionTreeClassifier(max_depth=depth), then count model.tree_.
    raise NotImplementedError("TODO: implement fit_depths")


def plot_boundaries(results: list[dict], X: np.ndarray, y: np.ndarray,
                    path: str = FIGURE_PATH) -> str:
    """Decision regions of each tree with the true circle; save to ``path`` and return it."""
    # TODO
    raise NotImplementedError("TODO: implement plot_boundaries")


def main() -> None:
    X, y = make_circle_data(n_samples=600, seed=0)
    X_test, y_test = make_circle_data(n_samples=400, seed=1)
    print(f"Circle data: {len(X)} training points, {y.mean():.2f} of them inside the circle")
    try:
        results = fit_depths(X, y, X_test, y_test)
        for r in results:
            print(f"depth {r['depth']}: {r['splits']} splits, test accuracy {r['test_acc']:.3f}, "
                  f"area error {r['area_error']:.3f}")
        print("Saved", plot_boundaries(results, X, y))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
