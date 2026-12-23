"""Starter for Chapter 4, Exercise 2: More Noise (Easy).

Generate the chapter's house data with noise standard deviations of $30,000 and $100,000, fit a
line to each and compare the R^2 scores. Is the model on the noisy data broken? To find out,
score the true line ``200 * size + 50,000`` on the same data.

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex02_more_noise/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/noise_comparison.png"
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


def fit_line(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept in dollars, from gradient descent on the standardized size."""
    # TODO: standardize the size and fit
    #       ml_from_scratch.LinearRegression(learning_rate=0.1, n_iters=1000).
    # TODO: convert the coefficient and the intercept back to dollars per square foot and
    #       dollars, as in the chapter.
    raise NotImplementedError("TODO: implement fit_line")


def run(noise: float, n_samples: int = 100, seed: int = 42) -> dict[str, float]:
    """Fit one noise level; report the line, its R^2 and the R^2 of the true line."""
    # TODO: generate the data, call fit_line, and score both the fitted line and the true
    #       line with ml_from_scratch.r2_score.
    raise NotImplementedError("TODO: implement run")


def expected_r2(noise: float, low: float = 500.0, high: float = 3500.0) -> float:
    """Population R^2 of the true line; the sizes are uniform on [low, high]."""
    # TODO: the variance of a uniform variable on [low, high] is (high - low)**2 / 12; use
    #       it to get signal variance / (signal variance + noise variance).
    raise NotImplementedError("TODO: implement expected_r2")


def plot_fits(results: dict[float, dict[str, float]], path: str = FIGURE_PATH) -> str:
    """Data, fitted line and true line for each noise level."""
    # TODO: draw the data, the fitted line and the true line for each noise level.
    raise NotImplementedError("TODO: implement plot_fits")


def main() -> None:
    for noise in (30_000.0, 100_000.0):
        _, y = make_house_data(noise=noise)
        print(f"noise {noise:,.0f}: price standard deviation {y.std():,.0f}")
    try:
        results = {noise: run(noise) for noise in (30_000.0, 100_000.0)}
        for noise, r in results.items():
            print(f"noise {noise:,.0f}: R^2 {r['r2']:.4f}, true line {r['r2_true_line']:.4f}")
        print(f"Figure saved to {plot_fits(results)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
