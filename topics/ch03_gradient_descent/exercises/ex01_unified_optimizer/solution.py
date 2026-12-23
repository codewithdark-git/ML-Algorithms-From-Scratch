"""Solution for Chapter 3, Exercise 1: Unified Optimizer (Easy).

One ``gradient_descent`` loop covers all three variants. The only thing that
changes between batch, stochastic and mini-batch descent is how many examples are
used to estimate the gradient at each update:

* ``batch_size=len(X)`` (also ``None`` or anything larger): batch gradient descent,
  one exact-gradient update per epoch;
* ``batch_size=1``: stochastic gradient descent, one update per example;
* anything in between: mini-batch descent, one update per batch.

The script checks that, on the same data and seed, the unified loop reproduces the
maintained ``batch_gradient_descent``, ``stochastic_gradient_descent`` and
``minibatch_gradient_descent`` functions from ``ml_from_scratch``.

The loop shuffles the rows in the full-batch case too, and the weights still agree
with batch descent. The full-batch gradient is a sum over all rows, and a sum does not
depend on the order of its terms. Only the rounding differs, by about 1e-16 per step.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import (
    StandardScaler,
    batch_gradient_descent,
    make_regression,
    minibatch_gradient_descent,
    stochastic_gradient_descent,
)


def make_data(
    n_samples: int = 300, n_features: int = 3, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized synthetic regression data (all features informative)."""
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
    """Batch, stochastic or mini-batch gradient descent for least squares.

    ``n_iters`` counts passes over the data (epochs); for batch descent one pass is one
    update. The returned cost history holds ``J = MSE / 2`` averaged over the pass, each
    error measured just before its own update. For batch descent that is the cost of the
    weights before the update.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if fit_intercept:
        X = np.column_stack((np.ones(X.shape[0]), X))
    n_samples, n_features = X.shape

    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    step = n_samples if batch_size is None else min(int(batch_size), n_samples)
    rng = np.random.default_rng(random_state)

    weights = np.zeros(n_features)
    cost_history: list[float] = []
    for _ in range(n_iters):
        order = rng.permutation(n_samples) if shuffle else np.arange(n_samples)

        squared_error = 0.0
        for start in range(0, n_samples, step):
            idx = order[start : start + step]
            errors = X[idx] @ weights - y[idx]
            # Average over the batch, so the step size does not depend on its length.
            weights -= learning_rate * (X[idx].T @ errors) / len(idx)
            squared_error += float(errors @ errors)
        cost_history.append(squared_error / (2 * n_samples))

    return weights, cost_history


def compare_with_maintained(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int | None,
    learning_rate: float = 0.01,
    n_iters: int = 20,
    seed: int = 0,
) -> float:
    """Largest absolute weight difference between the unified loop and the matching
    maintained function, run on the same data with the same seed."""
    ours, _ = gradient_descent(
        X, y, batch_size, learning_rate=learning_rate, n_iters=n_iters, random_state=seed
    )
    n_samples = len(y)
    if batch_size is None or batch_size >= n_samples:
        reference, _ = batch_gradient_descent(X, y, learning_rate=learning_rate, n_iters=n_iters)
    elif batch_size == 1:
        reference, _ = stochastic_gradient_descent(
            X, y, learning_rate=learning_rate, n_epochs=n_iters, random_state=seed
        )
    else:
        reference, _ = minibatch_gradient_descent(
            X,
            y,
            learning_rate=learning_rate,
            n_epochs=n_iters,
            batch_size=batch_size,
            random_state=seed,
        )
    return float(np.max(np.abs(ours - reference)))


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact minimizer (intercept first), used as the target for every variant."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def main() -> None:
    X, y = make_data()
    n_samples = len(y)
    w_star = least_squares_weights(X, y)
    print("Chapter 3, Exercise 1: Unified Optimizer")
    print(f"Data: {n_samples} examples, {X.shape[1]} standardized features")
    print(f"Least-squares weights: {np.round(w_star, 4)}")

    runs = {
        "batch (batch_size=n)": (n_samples, 0.1, 200),
        "SGD (batch_size=1)": (1, 0.01, 30),
        "mini-batch (batch_size=32)": (32, 0.05, 30),
    }
    print(
        f"\n{'variant':<28} {'lr':>5} {'iters':>6} {'final J':>9} {'|w - w*|':>9} {'max diff':>9}"
    )
    for name, (batch_size, lr, n_iters) in runs.items():
        w, cost = gradient_descent(
            X, y, batch_size, learning_rate=lr, n_iters=n_iters, random_state=42
        )
        gap = np.linalg.norm(w - w_star)
        diff = compare_with_maintained(X, y, batch_size, lr, n_iters, seed=42)
        print(f"{name:<28} {lr:>5} {n_iters:>6} {cost[-1]:>9.4f} {gap:>9.4f} {diff:>9.1e}")

    print(
        "\n'max diff' is the largest weight difference from the matching maintained"
        "\nfunction with the same seed; values near 1e-15 are rounding error."
        "\nThe full batch is shuffled as well, which only changes the order in which the"
        "\ngradient is summed, so it still matches batch descent."
    )


if __name__ == "__main__":
    main()
