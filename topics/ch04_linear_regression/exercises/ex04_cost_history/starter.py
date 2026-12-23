"""Starter for Chapter 4, Exercise 4: Cost History (Medium).

The class below is the chapter's ``LinearRegression``; it trains, but it does not record the
cost. Change ``fit`` so that it stores the cost of every iteration in ``self.cost_history_``,
then check that the cost never rises at a well-tuned learning rate.

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex04_cost_history/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/cost_history.png"


class LinearRegression:
    """The chapter's class."""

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
        # TODO: create self.cost_history_ as an empty list.

        for _ in range(self.n_iters):
            errors = X @ self.weights - y
            # TODO: append the cost np.mean(errors**2) / 2 to self.cost_history_.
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
    # TODO: return every t with costs[t] > costs[t - 1], ignoring increases below rtol
    #       times the previous cost.
    raise NotImplementedError("TODO: implement increases")


def plot_histories(histories: dict[float, list[float]], path: str = FIGURE_PATH) -> str:
    """Cost against iteration number: the first 50 iterations, and all of them."""
    # TODO: plot cost against iteration number for each learning rate.
    raise NotImplementedError("TODO: implement plot_histories")


def main() -> None:
    X, y = make_data()
    model = LinearRegression(learning_rate=0.1, n_iters=500).fit(X, y)
    print(f"Trained: intercept {model.intercept_:,.0f}, coefficient {model.coef_[0]:,.0f}")
    if not hasattr(model, "cost_history_"):
        print("Not finished yet: TODO: store the cost of every iteration in fit")
        return
    try:
        histories = {}
        for lr in (0.01, 0.1, 1.0):
            costs = LinearRegression(learning_rate=lr, n_iters=500).fit(X, y).cost_history_
            histories[lr] = costs
            print(f"lr={lr}: last cost {costs[-1]:.3e}, {len(increases(costs))} increases")
        print(f"Figure saved to {plot_histories(histories)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
