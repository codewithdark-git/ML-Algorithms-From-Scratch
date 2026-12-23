"""Starter for Chapter 3, Exercise 1: Unified Optimizer (Easy).

Write one gradient descent loop whose ``batch_size`` argument selects the variant:
``None`` or ``>= n_samples`` gives batch descent, ``1`` gives SGD, anything else gives
mini-batch descent. Then check it against the maintained functions in
``ml_from_scratch`` on the same data and seed.

Run from the repository root:
    python topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import StandardScaler, make_regression


def make_data(
    n_samples: int = 300, n_features: int = 3, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized synthetic regression data (provided, no TODO here)."""
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        noise=noise,
        bias=1.0,
        random_state=seed,
    )
    return StandardScaler().fit_transform(X), y


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int | None = None,
    learning_rate: float = 0.01,
    n_iters: int = 100,
    fit_intercept: bool = True,
    shuffle: bool = True,
    random_state: int | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Return ``(weights, cost_history)`` for batch, stochastic or mini-batch descent.

    ``weights`` has the intercept first when ``fit_intercept`` is true. ``n_iters``
    counts passes over the data (one pass is one update for batch descent). Each cost entry is
    ``sum(errors**2) / (2 * n_samples)`` accumulated over the updates of that pass.
    """
    # TODO: add a column of ones when fit_intercept is true.
    # TODO: pick the step: n_samples when batch_size is None or larger than n_samples,
    #       batch_size otherwise.
    # TODO: create rng = np.random.default_rng(random_state); permute the rows once per
    #       epoch when shuffle is true, for every batch size.
    # TODO: loop over batches, update weights with the batch-averaged gradient,
    #       and accumulate the squared errors for the cost history.
    raise NotImplementedError("TODO: implement gradient_descent")


def compare_with_maintained(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int | None,
    learning_rate: float = 0.01,
    n_iters: int = 20,
    seed: int = 0,
) -> float:
    """Largest absolute weight difference between your loop and the maintained
    ``batch_gradient_descent`` / ``stochastic_gradient_descent`` /
    ``minibatch_gradient_descent`` run with the same arguments and seed."""
    # TODO: call gradient_descent and the matching maintained function,
    #       then return np.max(np.abs(ours - reference)).
    raise NotImplementedError("TODO: implement compare_with_maintained")


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact minimizer, intercept first (provided)."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def main() -> None:
    X, y = make_data()
    print(f"Data: {X.shape[0]} examples, {X.shape[1]} features")
    try:
        for batch_size in (None, 1, 32):
            w, cost = gradient_descent(X, y, batch_size, random_state=42)
            diff = compare_with_maintained(X, y, batch_size, seed=42)
            print(f"batch_size={batch_size}: final J={cost[-1]:.4f}, max diff={diff:.1e}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
