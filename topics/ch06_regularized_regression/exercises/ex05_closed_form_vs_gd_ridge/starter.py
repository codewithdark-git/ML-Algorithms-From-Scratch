"""Starter for Chapter 6, Exercise 5: Closed-Form vs Gradient Descent for Ridge.

Fit the same Ridge model in closed form and by gradient descent, then compare
coefficients, accuracy and run time. The data is provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 6 --exercise 5 --variant starter
"""

from __future__ import annotations

import time  # noqa: F401

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler  # noqa: F401


def make_data(
    n_samples: int, n_features: int = 20, noise: float = 0.5, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized Gaussian features and a linear target."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))
    y = 3.0 + X @ rng.standard_normal(n_features) + rng.normal(0.0, noise, n_samples)
    return StandardScaler().fit_transform(X), y


def gradient_norm(model: RidgeRegression, X: np.ndarray, y: np.ndarray) -> float:
    """Norm of the Ridge gradient at the fitted weights; 0 at the exact minimum."""
    # TODO 3. Return the norm of the gradient of ||Xw - y||^2 / (2n) + (alpha / 2n) ||w||^2 at the
    #         fitted weights, with the intercept component (the mean error) included.
    raise NotImplementedError("TODO 3: write gradient_norm")


def compare_solvers(
    X: np.ndarray, y: np.ndarray, lam: float = 0.05, learning_rate: float = 0.3,
    n_iters: int = 300,
) -> dict:
    """Fit with both solvers, time them and measure how far apart they end."""
    # TODO 1. Both solvers take the same alpha = 2 n lam. Time each with time.perf_counter().
    # TODO 2. Return a dict with alpha, closed, gd, max_coef_diff, closed_gradient, gd_gradient,
    #         closed_time and gd_time.
    raise NotImplementedError("TODO 1: write compare_solvers")


def main() -> None:
    for n_samples in (100, 10_000):
        X, y = make_data(n_samples)
        print(f"{n_samples} samples, {X.shape[1]} features")
        for n_iters in (10, 50, 300):
            res = compare_solvers(X, y, n_iters=n_iters)
            print(f"  {n_iters:>3} steps: coefficient difference {res['max_coef_diff']:.1e}, "
                  f"gradient descent {1000 * res['gd_time']:.2f} ms, "
                  f"closed form {1000 * res['closed_time']:.2f} ms")
    # TODO 4: which method is faster, and which is more accurate?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
