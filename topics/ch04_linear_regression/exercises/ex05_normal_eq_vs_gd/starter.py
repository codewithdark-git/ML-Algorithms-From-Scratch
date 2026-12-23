"""Starter for Chapter 4, Exercise 5: Normal Equation vs Gradient Descent (Medium).

Fit the same data with ``fit_normal_equation()`` and with ``fit()``, on 100 and then on 10,000
examples. Compare the learned parameters and the time. Which is more accurate, which is
faster, and does the larger data set change the answer?

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex05_normal_eq_vs_gd/starter.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

TRUE_SLOPE = 200.0
TRUE_INTERCEPT = 50_000.0


def make_house_data(
    n_samples: int = 100, noise: float = 30_000.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's house prices: ``y = 200 x + 50,000 + noise``, x in square feet."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) * 3000 + 500
    y = TRUE_INTERCEPT + TRUE_SLOPE * X.ravel() + noise * rng.randn(n_samples)
    return X, y


def fit_exact(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept from ``fit_normal_equation`` on the raw size."""
    # TODO: use ml_from_scratch.LinearRegression().fit_normal_equation(X, y).
    raise NotImplementedError("TODO: implement fit_exact")


def fit_gd_raw(X: np.ndarray, y: np.ndarray, n_iters: int = 10_000) -> tuple[float, float]:
    """The chapter's first run: raw size, learning rate 1e-7."""
    # TODO: fit on the raw size with learning rate 1e-7.
    raise NotImplementedError("TODO: implement fit_gd_raw")


def fit_gd_scaled(X: np.ndarray, y: np.ndarray, n_iters: int = 1000) -> tuple[float, float]:
    """The chapter's second run: standardized size, learning rate 0.1.

    The scaling and the conversion back to dollars per square foot are part of the fit, so
    their time counts too.
    """
    # TODO: standardize the size, fit with learning rate 0.1, and convert the parameters
    #       back.
    raise NotImplementedError("TODO: implement fit_gd_scaled")


def timed(
    fit: Callable[[np.ndarray, np.ndarray], tuple[float, float]],
    X: np.ndarray,
    y: np.ndarray,
    repeats: int = 3,
) -> tuple[tuple[float, float], float]:
    """The fitted parameters and the median wall time in seconds."""
    # TODO: call fit repeats times and time each call with time.perf_counter().
    raise NotImplementedError("TODO: implement timed")


def main() -> None:
    for n in (100, 10_000):
        X, y = make_house_data(n)
        print(f"{n:,} examples, mean price {y.mean():,.0f}")
        try:
            for fit in (fit_exact, fit_gd_scaled, fit_gd_raw):
                (slope, intercept), seconds = timed(fit, X, y)
                print(f"  {fit.__name__:<14} {slope:9.4f} {intercept:12,.1f} {seconds:9.5f} s")
        except NotImplementedError as exc:
            print(f"Not finished yet: {exc}")
            return


if __name__ == "__main__":
    main()
