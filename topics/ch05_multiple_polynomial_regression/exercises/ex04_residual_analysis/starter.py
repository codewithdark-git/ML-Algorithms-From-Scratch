"""Starter for Chapter 5, Exercise 4: Residual Analysis.

Fit a line and a quadratic to the chapter's curved data and compare their
residuals. The data and the plot are provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 4 --variant starter
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, r2_score  # noqa: F401

FIGURE_PATH = "figures/generated/residual_analysis.png"


def make_curved_data(n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's data. ``RandomState(42)`` repeats its ``np.random.seed(42)`` stream."""
    rng = np.random.RandomState(42)
    x = rng.rand(n_samples) * 10 - 5
    return x, 2 * x**2 + 3 * x + 10 + rng.randn(n_samples) * 5


def fit_polynomial(
    x: np.ndarray, y: np.ndarray, degree: int, learning_rate: float = 0.1, n_iters: int = 2000
) -> np.ndarray:
    """Fit a polynomial on standardized powers of ``x`` and return its predictions."""
    # TODO 1. Build the powers x, ..., x^degree, standardize them, fit LinearRegression, and
    #         return the predictions for the same points.
    raise NotImplementedError("TODO 1: write fit_polynomial")


def binned_residual_means(
    y_pred: np.ndarray, residuals: np.ndarray, n_bins: int = 5
) -> np.ndarray:
    """Mean residual in ``n_bins`` equal-sized groups, ordered by prediction."""
    # TODO 3. Sort the residuals by y_pred, cut them into n_bins groups (np.array_split) and
    #         return the mean of each group.
    raise NotImplementedError("TODO 3: write binned_residual_means")


def plot_residuals(results: dict, path: str = FIGURE_PATH) -> str:
    """Residuals against predictions, one panel per model."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, result) in zip(axes, results.items()):
        ax.scatter(result["y_pred"], result["residuals"], s=20, alpha=0.7)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set(xlabel="predicted value", ylabel="residual", title=f"{name} fit")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    x, y = make_curved_data()
    print(f"{len(y)} points from y = 2x^2 + 3x + 10 + noise")
    results = {}
    for name, degree in (("Linear", 1), ("Quadratic", 2)):
        y_pred = fit_polynomial(x, y, degree)
        # TODO 2: a residual is actual minus predicted.
        residuals = np.full_like(y, np.nan)
        results[name] = {"y_pred": y_pred, "residuals": residuals}
        print(f"{name}: R^2 = {r2_score(y, y_pred):.4f}, "
              f"group means = {binned_residual_means(y_pred, residuals).round(2)}")
    print(f"Saved {plot_residuals(results)}")
    # TODO 4: what does each pattern say about its model?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
