"""
Solution for Exercise 6: Nonlinear Boundary
Chapter 10 - Decision Trees
Difficulty: Hard

Points inside a circle are class 1, points outside are class 0. A decision
tree can only make axis-aligned cuts, so it approximates the circle with a
staircase of rectangles. Count the splits a tree needs and compare a shallow
(depth 3) and a deep (depth 8) tree, both by test accuracy and by how much of
the plane each one labels differently from the true circle.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import DecisionTreeClassifier, accuracy_score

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
    """Number of internal (split) nodes."""
    if node.is_leaf():
        return 0
    return 1 + count_splits(node.left) + count_splits(node.right)


def count_leaves(node) -> int:
    """Number of leaves."""
    if node.is_leaf():
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


def grid(extent: float = EXTENT, n: int = 150) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regular n x n grid over the square; returns xx, yy and the stacked points."""
    xs = np.linspace(-extent, extent, n)
    xx, yy = np.meshgrid(xs, xs)
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def area_error(model, radius: float = RADIUS, extent: float = EXTENT, n: int = 150) -> float:
    """Fraction of the square where the tree disagrees with the true circle."""
    _, _, pts = grid(extent, n)
    truth = (np.sum(pts**2, axis=1) < radius**2).astype(int)
    return float(np.mean(model.predict(pts) != truth))


def fit_depths(X_train, y_train, X_test, y_test, depths=(3, 8)) -> list[dict]:
    """Fit one tree per depth and record splits, leaves, test accuracy and area error."""
    results = []
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
        results.append({
            "depth": depth,
            "model": model,
            "splits": count_splits(model.tree_),
            "leaves": count_leaves(model.tree_),
            "test_acc": accuracy_score(y_test, model.predict(X_test)),
            "area_error": area_error(model),
        })
    return results


def plot_boundaries(results: list[dict], X: np.ndarray, y: np.ndarray,
                    path: str = FIGURE_PATH) -> str:
    """Decision regions of each tree with the true circle overlaid."""
    xx, yy, pts = grid(n=200)
    theta = np.linspace(0, 2 * np.pi, 200)
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    for ax, r in zip(np.atleast_1d(axes), results):
        zz = r["model"].predict(pts).reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.3, cmap="RdBu")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", s=12, edgecolors="k", linewidths=0.3)
        ax.plot(RADIUS * np.cos(theta), RADIUS * np.sin(theta), "k--", lw=1.5)
        ax.set_title(f"depth {r['depth']}: {r['splits']} splits, "
                     f"area error {r['area_error']:.3f}")
        ax.set_aspect("equal")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_samples: int = 600, seed: int = 0) -> list[dict]:
    X, y = make_circle_data(n_samples=n_samples, seed=seed)
    X_test, y_test = make_circle_data(n_samples=400, seed=seed + 1)
    print(f"Circle data: {len(X)} train / {len(X_test)} test points, "
          f"{y.mean():.2f} of them inside the circle")

    results = fit_depths(X, y, X_test, y_test, depths=(1, 2, 3, 4, 5, 6, 8, 10))
    print(f"{'depth':>5} {'splits':>6} {'leaves':>6} {'test acc':>9} {'area err':>9}")
    for r in results:
        print(f"{r['depth']:>5} {r['splits']:>6} {r['leaves']:>6} "
              f"{r['test_acc']:>9.3f} {r['area_error']:>9.3f}")
    shallow, deep = (next(r for r in results if r["depth"] == d) for d in (3, 8))
    print(f"\nDepth 3 uses {shallow['splits']} splits, depth 8 uses {deep['splits']}.")
    print("Each split is a horizontal or vertical cut, so the circle becomes a staircase;")
    print("more depth gives a finer staircase. Once every leaf is pure, extra depth changes nothing.")
    print(f"Saved {plot_boundaries([shallow, deep], X, y)}")
    return results


if __name__ == "__main__":
    main()
