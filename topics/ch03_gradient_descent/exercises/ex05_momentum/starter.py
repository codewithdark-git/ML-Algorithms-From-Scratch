"""Starter for Chapter 3, Exercise 5: Momentum (Hard).

Add momentum, ``v <- beta * v + gradient`` and ``w <- w - alpha * v``, to mini-batch gradient
descent. Compare ``beta = 0`` with ``beta = 0.9`` on data whose first feature is scaled by 10,
at the same learning rate and at the best learning rate of each.

Run from the repository root:
    python topics/ch03_gradient_descent/exercises/ex05_momentum/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/momentum_comparison.png"
LEARNING_RATES = (0.0025, 0.005, 0.01, 0.015, 0.02)  # plain descent fails from 0.0225 on


def make_elongated_data(
    n_samples: int = 1000, stretch: float = 10.0, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x1 - 1.5 x2 + noise``, where x1 has ``stretch`` times the scale of x2.

    The features are not standardized: that would remove the narrow valley.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    X[:, 0] *= stretch
    y = 1.0 + X @ np.array([2.0, -1.5]) + noise * rng.standard_normal(n_samples)
    return X, y


def minibatch_momentum(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    n_epochs: int = 20,
    batch_size: int = 32,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mini-batch gradient descent with momentum.

    Returns the final weights (intercept first) and the weight path, which holds the
    zero starting point and the weights after every update.
    """
    # TODO: raise ValueError unless 0 <= momentum < 1.
    # TODO: start weights and velocity at zero; draw one permutation per epoch from
    #       np.random.default_rng(random_state).
    # TODO: for every batch compute the averaged gradient, update the velocity, then the
    #       weights, and store a copy of the weights in the path.
    raise NotImplementedError("TODO: implement minibatch_momentum")


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The exact minimum, intercept first."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def condition_number(X: np.ndarray) -> float:
    """Ratio of the largest to the smallest curvature of the cost surface."""
    # TODO: add the column of ones and return np.linalg.cond of A.T @ A / len(X).
    raise NotImplementedError("TODO: implement condition_number")


def excess_cost(path: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Full-data cost above the minimum for every point of a weight path."""
    # TODO: compute the full-data cost of every row of path and subtract the cost of the
    #       least-squares weights.
    raise NotImplementedError("TODO: implement excess_cost")


def updates_to_reach(excess: np.ndarray, tol: float) -> int | None:
    """First update whose excess cost is at most ``tol``, or None if there is none."""
    # TODO: return the index of the first entry at or below tol, else None.
    raise NotImplementedError("TODO: implement updates_to_reach")


def sweep(
    X: np.ndarray, y: np.ndarray, tol: float = 0.05, n_epochs: int = 40, seed: int = 0
) -> dict[float, dict[float, int | None]]:
    """``{beta: {learning_rate: updates to reach tol}}`` for beta 0 and 0.9."""
    # TODO: run minibatch_momentum for beta 0 and 0.9 with every rate in LEARNING_RATES.
    raise NotImplementedError("TODO: implement sweep")


def plot_runs(
    paths: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """Weight paths over the cost contours, and the excess cost after every update."""
    # TODO: draw the weight paths over the cost contours, and the excess cost.
    raise NotImplementedError("TODO: implement plot_runs")


def main() -> None:
    X, y = make_elongated_data()
    print(f"{len(y)} examples, feature standard deviations {np.round(X.std(axis=0), 2)}")
    try:
        print(f"Condition number: {condition_number(X):.0f}")
        for beta, runs in sweep(X, y).items():
            print(f"beta={beta}: updates until the cost is within 0.05 of the minimum: {runs}")
        paths = {
            f"beta={beta}": minibatch_momentum(X, y, 0.005, beta, 10, random_state=0)[1]
            for beta in (0.0, 0.9)
        }
        print(f"Figure saved to {plot_runs(paths, X, y)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
