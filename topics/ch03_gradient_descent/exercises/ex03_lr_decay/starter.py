"""Starter for Chapter 3, Exercise 3: Learning Rate Decay (Medium).

Add the schedule ``alpha(t) = alpha_0 / (1 + d * t)`` to stochastic gradient descent, with
``t`` the epoch number starting at 0. Then compare a run with decay and a run without it:
which one ends closer to the minimum?

Run from the repository root:
    python topics/ch03_gradient_descent/exercises/ex03_lr_decay/starter.py
"""

from __future__ import annotations

import numpy as np

FIGURE_PATH = "figures/generated/lr_decay_comparison.png"
TRUE_WEIGHTS = np.array([1.0, 2.0, -1.0])  # intercept, w1, w2


def make_data(
    n_samples: int = 200, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x1 - x2 + noise`` with standard normal features."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    y = TRUE_WEIGHTS[0] + X @ TRUE_WEIGHTS[1:] + noise * rng.standard_normal(n_samples)
    return X, y


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The exact minimum of the cost, intercept first."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def sgd_with_decay(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    decay_rate: float = 0.0,
    n_epochs: int = 100,
    random_state: int | None = None,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """SGD with ``alpha(t) = learning_rate / (1 + decay_rate * t)``, t = epoch.

    ``decay_rate=0`` is plain SGD. Returns the final weights, the average cost seen in
    each epoch, and the weight path of shape ``(n_epochs + 1, n_weights)``: the starting
    point followed by the weights at the end of every epoch.
    """
    # TODO: raise ValueError when decay_rate is negative.
    # TODO: add the column of ones and start from zero weights; create one generator with
    #       np.random.default_rng(random_state).
    # TODO: in every epoch compute alpha from the schedule, visit the rows in the order
    #       rng.permutation(len(y)), and update the weights after each row.
    # TODO: after every epoch append the average cost and a copy of the weights.
    raise NotImplementedError("TODO: implement sgd_with_decay")


def distances(path: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Euclidean distance from every point of a weight path to ``target``."""
    # TODO: return the norm of (path - target) for every row of path.
    raise NotImplementedError("TODO: implement distances")


def plot_runs(paths: dict[str, np.ndarray], w_star: np.ndarray, path: str = FIGURE_PATH) -> str:
    """Weight paths in the (w1, w2) plane, a zoom on the minimum, and the distances."""
    # TODO: plot column 1 against column 2 of each path, mark w_star, and create the
    #       folder before savefig.
    raise NotImplementedError("TODO: implement plot_runs")


def main() -> None:
    X, y = make_data()
    w_star = least_squares_weights(X, y)
    print(f"{len(y)} examples, least-squares minimum {np.round(w_star, 4)}")
    try:
        paths = {}
        for d in (0.0, 0.1):
            _, _, path = sgd_with_decay(X, y, 0.1, d, n_epochs=100, random_state=0)
            print(f"d={d}: final distance to the minimum {distances(path, w_star)[-1]:.4f}")
            paths[f"d={d}"] = path
        print(f"Figure saved to {plot_runs(paths, w_star)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
