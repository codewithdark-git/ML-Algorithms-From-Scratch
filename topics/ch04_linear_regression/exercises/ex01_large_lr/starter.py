"""Starter for Chapter 4, Exercise 1: Large Learning Rate (Easy).

Train ``LinearRegression`` with learning rate 0.001 on the chapter's unscaled house data. Does
the cost converge, diverge or oscillate? Plot it and explain what you see.

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex01_large_lr/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/large_lr_cost_curve.png"


def make_house_data(
    n_samples: int = 100, noise: float = 30_000.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's house prices: ``y = 200 x + 50,000 + noise``, x in square feet."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) * 3000 + 500
    y = 50_000 + 200 * X.ravel() + noise * rng.randn(n_samples)
    return X, y


def stability_limit(X: np.ndarray) -> float:
    """Largest stable learning rate for batch gradient descent, ``2 / lambda_max``."""
    # TODO: add the column of ones, form A.T @ A / len(X), and return 2 divided by its
    #       largest eigenvalue (np.linalg.eigvalsh sorts them in ascending order).
    raise NotImplementedError("TODO: implement stability_limit")


def cost_curve(X: np.ndarray, y: np.ndarray, learning_rate: float, n_iters: int) -> np.ndarray:
    """Cost before training and after every iteration.

    ``LinearRegression`` stops early when the cost overflows, so a diverging run returns
    fewer than ``n_iters + 1`` values and its last value is infinite or NaN.
    """
    # TODO: fit ml_from_scratch.LinearRegression with this learning rate and n_iters.
    # TODO: return the cost at zero weights, np.mean(y**2) / 2, followed by
    #       model.cost_history_, as one array.
    raise NotImplementedError("TODO: implement cost_curve")


def classify(costs: np.ndarray) -> str:
    """Label a cost curve ``"diverged"``, ``"oscillating"`` or ``"decreasing"``."""
    # TODO: compare the last cost with the first (watch for inf and nan), then look for
    #       any step on which the cost rises.
    raise NotImplementedError("TODO: implement classify")


def plot_curves(curves: dict[str, np.ndarray], path: str = FIGURE_PATH) -> str:
    """The first run on its own, and all runs together."""
    # TODO: plot every curve on a log axis, leaving out non-finite values.
    raise NotImplementedError("TODO: implement plot_curves")


def main() -> None:
    X, y = make_house_data()
    print(f"{len(y)} houses, sizes {X.min():.0f} to {X.max():.0f} sq ft")
    try:
        curves = {}
        for lr in (1e-3, 1e-7):
            curves[f"lr = {lr:g}"] = costs = cost_curve(X, y, lr, 10_000)
            print(f"lr = {lr:g}: {len(costs) - 1} iterations, {classify(costs)}")
        print(f"Largest stable learning rate: {stability_limit(X):.2e}")
        print(f"Figure saved to {plot_curves(curves)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
