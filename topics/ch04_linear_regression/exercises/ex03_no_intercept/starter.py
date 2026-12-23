"""Starter for Chapter 4, Exercise 3: No Intercept (Medium).

Train ``LinearRegression`` with ``fit_intercept=True`` and with ``fit_intercept=False`` on the
same data and compare the R^2 scores. Try the raw size and the standardized size: the answer
is very different.

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex03_no_intercept/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression

FIGURE_PATH = "figures/generated/no_intercept_comparison.png"


def make_house_data(
    n_samples: int = 100, noise: float = 30_000.0, base_price: float = 50_000.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's house prices: ``y = 200 x + base_price + noise``, x in square feet."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) * 3000 + 500
    y = base_price + 200 * X.ravel() + noise * rng.randn(n_samples)
    return X, y


def standardize(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0)


def train(X: np.ndarray, y: np.ndarray, fit_intercept: bool) -> LinearRegression:
    """Gradient descent run to convergence, with or without an intercept.

    The learning rate is ``1 / lambda_max``, half the stability limit. That gives about 2e-7
    on the raw size and about 1 on the standardized size.
    """
    # TODO: compute 1 / lambda_max from A.T @ A / len(X), where A includes the column of
    #       ones only when fit_intercept is true.
    # TODO: fit LinearRegression with that rate and 1000 iterations.
    raise NotImplementedError("TODO: implement train")


def compare(X: np.ndarray, y: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """``(slope, intercept, R^2)`` with and without an intercept, for one feature.

    With an intercept, gradient descent runs on the standardized feature and the line is
    converted back. On the raw size it would stop with the intercept still near zero (see
    the chapter), and the comparison would show nothing. Without an intercept there is only
    one weight, so the raw feature is fine; standardizing it would move the origin.
    """
    # TODO: train with an intercept on standardize(X) and convert the line back to the
    #       units of X.
    # TODO: train without an intercept on X itself.
    # TODO: return {'with': (slope, intercept, r2), 'without': (slope, 0.0, r2)}.
    raise NotImplementedError("TODO: implement compare")


def cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The data sets of the comparison."""
    X, y = make_house_data()
    return {
        "raw size": (X, y),
        "standardized size": (standardize(X), y),
        "standardized size, centered price": (standardize(X), y - y.mean()),
        "raw size, no base price": make_house_data(base_price=0.0),
    }


def plot_fits(path: str = FIGURE_PATH) -> str:
    """Both lines on the raw and on the standardized size."""
    # TODO: draw both lines for 'raw size' and for 'standardized size'.
    raise NotImplementedError("TODO: implement plot_fits")


def main() -> None:
    data = cases()
    print(f"Data sets: {', '.join(data)}")
    try:
        for name, (X, y) in data.items():
            fits = compare(X, y)
            print(f"{name}: R^2 {fits['with'][2]:.4f} with, {fits['without'][2]:.4f} without")
        print(f"Figure saved to {plot_fits()}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
