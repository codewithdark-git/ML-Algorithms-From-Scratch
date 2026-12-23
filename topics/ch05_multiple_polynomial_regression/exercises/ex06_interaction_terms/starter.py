"""Starter for Chapter 5, Exercise 6: Interaction Terms.

Fit data from y = 5 x1 + 3 x2 + 2 x1 x2 + noise with and without the product
column x1 * x2. The plot and the report are provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 6 --variant starter
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, r2_score  # noqa: F401

TRUE_COEF = np.array([5.0, 3.0, 2.0])  # x1, x2, x1 * x2
FIGURE_PATH = "figures/generated/interaction_terms_residuals.png"


def make_interaction_data(
    n_samples: int = 200, feature_mean: float = 0.0, noise: float = 1.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian features with the given mean, and the target above."""
    rng = np.random.default_rng(random_state)
    X = feature_mean + rng.standard_normal((n_samples, 2))
    y = add_interaction(X) @ TRUE_COEF + rng.normal(0.0, noise, n_samples)
    return X, y


def add_interaction(X: np.ndarray) -> np.ndarray:
    """Append the column ``x1 * x2``."""
    # TODO 1. Return X with a third column holding x1 * x2.
    raise NotImplementedError("TODO 1: write add_interaction")


def compare_models(X: np.ndarray, y: np.ndarray, n_iters: int = 5000) -> dict:
    """Fit both models by gradient descent; return coefficients, R^2 and residuals."""
    # TODO 2. Fit LinearRegression once on X and once on add_interaction(X). Return
    #         {"without": {...}, "with": {...}} with coef, intercept, r2, y_pred and residuals.
    raise NotImplementedError("TODO 2: write compare_models")


def plot_residuals(X: np.ndarray, results: dict, path: str = FIGURE_PATH) -> str:
    """Residuals against predictions, colored by the sign of ``x1 * x2``."""
    import matplotlib.pyplot as plt

    positive = X[:, 0] * X[:, 1] > 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (name, result) in zip(axes, results.items()):
        for mask, label in ((positive, "x1 x2 > 0"), (~positive, "x1 x2 < 0")):
            ax.scatter(result["y_pred"][mask], result["residuals"][mask], s=18, label=label)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set(xlabel="predicted value", ylabel="residual", title=f"{name} the interaction term")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    print("y = 5 x1 + 3 x2 + 2 x1 x2 + N(0, 1)")
    for mean in (0.0, 2.0):
        X, y = make_interaction_data(feature_mean=mean)
        results = compare_models(X, y)
        print(f"Features with mean {mean:g}:")
        for name, result in results.items():
            print(f"  {name:>7} interaction: R^2 = {result['r2']:.4f}, coef = {result['coef']}")
        if mean == 0.0:
            print(f"Saved {plot_residuals(X, results)}")
    # TODO 3: why do x1 and x2 get different coefficients when the features average 2?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
