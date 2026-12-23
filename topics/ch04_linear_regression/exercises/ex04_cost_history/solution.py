"""Solution for Chapter 4, Exercise 4: Cost History (Medium).

The chapter's ``LinearRegression.fit`` with two added lines: one that creates
``self.cost_history_`` and one that appends the cost inside the loop. The errors needed
for the gradient are already there, so the cost is almost free.

Each entry is the cost of the weights *before* that iteration's update, so the first
entry is the cost at zero weights. The maintained ``ml_from_scratch.LinearRegression``
records the cost *after* the update; its history is the same curve shifted by one step.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURE_PATH = "figures/generated/cost_history.png"


class LinearRegression:
    """The chapter's class with a cost history."""

    def __init__(
        self, learning_rate: float = 0.01, n_iters: int = 1000, fit_intercept: bool = True
    ) -> None:
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).ravel()
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.cost_history_: list[float] = []  # new: start empty on every call to fit

        for _ in range(self.n_iters):
            errors = X @ self.weights - y
            self.cost_history_.append(float(np.mean(errors**2) / 2))  # new
            gradient = X.T @ errors / n_samples
            self.weights -= self.learning_rate * gradient

        if self.fit_intercept:
            self.intercept_ = float(self.weights[0])
            self.coef_ = self.weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = self.weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def make_data() -> tuple[np.ndarray, np.ndarray]:
    """The chapter's 100 houses with the size standardized, prices in dollars."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(42)
    X = rng.rand(100, 1) * 3000 + 500
    y = 50_000 + 200 * X.ravel() + 30_000 * rng.randn(100)
    return (X - X.mean()) / X.std(), y


def increases(costs: list[float], rtol: float = 1e-12) -> list[int]:
    """Iterations at which the cost is higher than one step before.

    Increases smaller than ``rtol`` times the previous cost are ignored: once the run has
    converged, the last digits go up and down from rounding alone.
    """
    c = np.asarray(costs)
    return [int(t) for t in np.flatnonzero(np.diff(c) > rtol * c[:-1]) + 1]


def plot_histories(histories: dict[float, list[float]], path: str = FIGURE_PATH) -> str:
    """Cost against iteration number: the first 50 iterations, and all of them."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for lr, costs in histories.items():
        axes[0].plot(costs[:50], ".-", label=f"lr = {lr}")
        axes[1].plot(costs, label=f"lr = {lr}")
    axes[0].set_title("First 50 iterations")
    axes[1].set_title("Full history")
    axes[0].set_ylabel("cost J")
    axes[0].legend()
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylim(2e8, 1e13)
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_data()
    print("Chapter 4, Exercise 4: Cost History")
    print("100 houses, standardized size, 500 iterations\n")
    print(
        f"{'learning rate':>14} {'first cost':>11} {'last cost':>11} {'increases':>10}  monotonic"
    )
    histories = {}
    for lr in (0.01, 0.1, 1.0, 2.05):
        costs = LinearRegression(learning_rate=lr, n_iters=500).fit(X, y).cost_history_
        histories[lr] = costs
        ups = increases(costs)
        print(f"{lr:>14} {costs[0]:>11.3e} {costs[-1]:>11.3e} {len(ups):>10}  {not ups}")
    print(
        "\nThe cost never rises at 0.01, 0.1 and 1.0. The limit for this standardized feature is"
        "\n2, and just above it, at 2.05, the cost rises at every step. At 0.01 the curve is"
        "\nmonotonic too, but slow: a falling curve shows a stable rate, not a finished run."
    )
    print(f"Figure saved to {plot_histories(histories)}")


if __name__ == "__main__":
    main()
