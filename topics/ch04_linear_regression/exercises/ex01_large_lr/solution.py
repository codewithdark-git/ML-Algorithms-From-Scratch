"""Solution for Chapter 4, Exercise 1: Large Learning Rate (Easy).

``LinearRegression`` is trained with learning rate 0.001 on the chapter's unscaled
house data, 10,000 times the rate used in the chapter. The cost diverges.

The reason is the curvature of the cost. Batch gradient descent multiplies the error
along the steepest direction by ``1 - alpha * lambda_max`` at every step, where
``lambda_max`` is the largest eigenvalue of ``X^T X / m`` (with the column of ones). The
error shrinks only while ``alpha < 2 / lambda_max``. With sizes in the thousands,
``lambda_max`` is in the millions, so the limit is far below 0.001.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import LinearRegression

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
    A = np.column_stack((np.ones(len(X)), X))
    return float(2 / np.linalg.eigvalsh(A.T @ A / len(X))[-1])


def cost_curve(X: np.ndarray, y: np.ndarray, learning_rate: float, n_iters: int) -> np.ndarray:
    """Cost before training and after every iteration.

    ``LinearRegression`` stops early when the cost overflows, so a diverging run returns
    fewer than ``n_iters + 1`` values and its last value is infinite or NaN.
    """
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # overflow is the expected result
        model = LinearRegression(learning_rate=learning_rate, n_iters=n_iters).fit(X, y)
    return np.array([np.mean(y**2) / 2, *model.cost_history_])


def classify(costs: np.ndarray) -> str:
    """Label a cost curve ``"diverged"``, ``"oscillating"`` or ``"decreasing"``."""
    if not np.isfinite(costs[-1]) or costs[-1] > costs[0]:
        return "diverged"
    # Allow for rounding error once the cost no longer changes.
    if np.any(np.diff(costs) > 1e-9 * costs[0]):
        return "oscillating"
    return "decreasing"


def plot_curves(curves: dict[str, np.ndarray], path: str = FIGURE_PATH) -> str:
    """The first run on its own, and all runs together."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    first_label, first = next(iter(curves.items()))
    # Take the logarithm here: Matplotlib's own log axis overflows near the largest float.
    axes[0].plot(np.log10(first[np.isfinite(first)]), "o-", color="tab:red", ms=3)
    axes[0].set_ylabel("log10 of the cost J")
    axes[0].set_title(f"{first_label}, {len(first) - 1} iterations")
    axes[0].set_xlabel("iteration")
    for label, costs in curves.items():
        finite = costs[costs < 1e30]  # far above the cut below
        # Shift by one so that iteration 0 fits on the log axis.
        axes[1].loglog(np.arange(1, len(finite) + 1), finite, label=label)
    axes[1].set_ylim(1e8, 1e20)
    axes[1].set_title("All learning rates (vertical axis cut at 1e20)")
    axes[1].set_xlabel("iteration + 1")
    axes[1].legend()
    axes[1].set_ylabel("cost J")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_house_data()
    n_iters = 10_000
    limit = stability_limit(X)
    print("Chapter 4, Exercise 1: Large Learning Rate")
    print(f"Stability limit 2 / lambda_max on the unscaled data: {limit:.2e}\n")

    curves = {}
    print(f"{'learning rate':>14} {'iterations run':>15} {'last cost':>11}  result")
    for lr in (1e-3, 1e-6, 1e-7, 1e-8):
        costs = cost_curve(X, y, lr, n_iters)
        curves[f"lr = {lr:g}"] = costs
        print(f"{lr:>14g} {len(costs) - 1:>15,} {costs[-1]:>11.3e}  {classify(costs)}")

    costs = curves["lr = 0.001"]
    predicted = (1 - 1e-3 * 2 / limit) ** 2
    print(
        f"\nAt 0.001 the cost grows {costs[3] / costs[2]:.3g} times per iteration; the theory,"
        f"\n(1 - alpha * lambda_max)^2, predicts {predicted:.3g}. The cost overflows after "
        f"{len(costs) - 1}\niterations, so the remaining {n_iters - len(costs) + 1:,} never run."
        "\nThe weights jump from one side of the minimum to the other and land farther away"
        "\neach time. The cost itself does not oscillate: it only grows."
    )

    X_scaled = (X - X.mean()) / X.std()
    scaled = cost_curve(X_scaled, y, 1e-3, n_iters)
    print(
        f"\nOn the standardized feature the limit is {stability_limit(X_scaled):.0f} and 0.001 is "
        f"safe: last cost {scaled[-1]:.3e}, {classify(scaled)}."
    )
    print(f"Figure saved to {plot_curves(curves)}")


if __name__ == "__main__":
    main()
