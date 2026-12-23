"""Starter for Chapter 3, Exercise 2: Effect of Shuffling (Easy).

Sort a regression data set by its target, train the maintained
``stochastic_gradient_descent`` with and without shuffling, and compare the cost
curves. Compare two curves: the running cost the function returns, and the full-data
cost of the weights at the end of each epoch.

Run from the repository root:
    python topics/ch03_gradient_descent/exercises/ex02_shuffling_effect/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/shuffling_effect.png"


def make_sorted_data(
    n_samples: int = 500, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x1 - x2 + noise`` with the rows sorted by y (provided)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + noise * rng.standard_normal(n_samples)
    order = np.argsort(y)
    return X[order], y[order]


def full_cost(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """``J = MSE / 2`` of intercept-first ``weights`` on the whole data set."""
    # TODO: compute the errors weights[0] + X @ weights[1:] - y and return J.
    raise NotImplementedError("TODO: implement full_cost")


def optimal_cost(X: np.ndarray, y: np.ndarray) -> float:
    """Lowest achievable cost, from the least-squares weights."""
    # TODO: solve least squares with np.linalg.lstsq on [1, X] and call full_cost.
    raise NotImplementedError("TODO: implement optimal_cost")


def sgd_cost_curves(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    n_epochs: int = 15,
    seed: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """For ``"shuffled"`` (shuffle=True) and ``"sorted"`` (shuffle=False) return a dict
    with ``"running"`` (cost history returned by SGD), ``"full"`` (full-data cost after
    each epoch) and ``"weights"`` (final weights)."""
    # TODO: call ml_from_scratch.stochastic_gradient_descent with random_state=seed.
    # TODO: it always starts from zero weights, so get the weights after epoch k by
    #       running it for k epochs (same seed, so the runs share their first epochs).
    raise NotImplementedError("TODO: implement sgd_cost_curves")


def plot_cost_curves(
    curves: dict[str, dict[str, np.ndarray]], j_star: float, path: str = FIGURE_PATH
) -> str:
    """Plot running and full-data cost for both runs, save to ``path``, return it."""
    # TODO: two panels (running, full), log y axis, a dashed line at j_star;
    #       call os.makedirs on the folder before savefig.
    raise NotImplementedError("TODO: implement plot_cost_curves")


def main() -> None:
    X, y = make_sorted_data()
    print(f"{len(y)} examples, targets from {y[0]:.2f} to {y[-1]:.2f}")
    try:
        j_star = optimal_cost(X, y)
        curves = sgd_cost_curves(X, y)
        for name, c in curves.items():
            print(f"{name}: final full-data cost {c['full'][-1]:.4f} (J* = {j_star:.4f})")
        print(f"Figure saved to {plot_cost_curves(curves, j_star)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
