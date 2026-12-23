"""Starter for Chapter 4, Exercise 6: Scaling Crossover (Hard).

For 100, 1,000, 10,000 and 100,000 examples with 10 features, time how long the Normal
Equation and gradient descent take to reach a test R^2 of 0.90. Does gradient descent
become faster at some size? Use the operation counts in the chapter's tip box to explain it.

Run from the repository root:
    python topics/ch04_linear_regression/exercises/ex06_scaling_crossover/starter.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ml_from_scratch import StandardScaler, train_test_split

FIGURE_PATH = "figures/generated/scaling_crossover.png"
SIZES = (100, 1_000, 10_000, 100_000)
TARGET_R2 = 0.90


def make_data(
    n_samples: int, n_features: int = 10, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardized train and test data in which the best possible R^2 is about 0.96.

    Returns ``A_train, A_test, y_train, y_test``; the A matrices start with a column of ones.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    weights = rng.choice([-1.0, 1.0], n_features) / np.sqrt(n_features)  # signal variance 1
    y = 2.0 + X @ weights + 0.2 * rng.standard_normal(n_samples)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
    scaler = StandardScaler().fit(X_train)
    A_train = np.column_stack((np.ones(len(X_train)), scaler.transform(X_train)))
    A_test = np.column_stack((np.ones(len(X_test)), scaler.transform(X_test)))
    return A_train, A_test, y_train, y_test


def normal_equation(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The chapter's ``fit_normal_equation``: solve ``(A^T A) w = A^T y``."""
    # TODO: use np.linalg.solve; do not invert the matrix.
    raise NotImplementedError("TODO: implement normal_equation")


def gradient_descent(
    A: np.ndarray, y: np.ndarray, n_iters: int, learning_rate: float = 0.1
) -> np.ndarray:
    """The chapter's ``fit`` loop, without a cost history that would slow it down."""
    # TODO: run exactly n_iters batch updates from zero weights.
    raise NotImplementedError("TODO: implement gradient_descent")


def iterations_needed(
    A: np.ndarray,
    y: np.ndarray,
    A_test: np.ndarray,
    y_test: np.ndarray,
    target: float = TARGET_R2,
    learning_rate: float = 0.1,
    max_iters: int = 2_000,
) -> int | None:
    """Fewest gradient descent iterations whose test R^2 reaches ``target``, or None."""
    # TODO: run gradient descent and score the test set with ml_from_scratch.r2_score
    #       after every update; return the first iteration that reaches the target.
    raise NotImplementedError("TODO: implement iterations_needed")


def median_seconds(task: Callable[[], object], repeats: int) -> float:
    """Median wall time of ``task`` after one untimed warm-up call."""
    # TODO: call task once untimed, then time it repeats times.
    raise NotImplementedError("TODO: implement median_seconds")


def measure(n_samples: int, n_features: int = 10, repeats: int = 15) -> dict[str, float]:
    """Times, iteration count and test R^2 of both methods on one data set."""
    # TODO: call make_data and iterations_needed, then time normal_equation and a
    #       gradient_descent run of exactly that many iterations.
    # TODO: return a dict with ne_seconds, gd_seconds, gd_iters, ne_r2 and gd_r2.
    raise NotImplementedError("TODO: implement measure")


def first_crossover(values: tuple[int, ...], results: list[dict[str, float]]) -> int | None:
    """Smallest value from which gradient descent stays faster to the end, or None."""
    # TODO: return the first value after which gradient descent is never slower again.
    raise NotImplementedError("TODO: implement first_crossover")


def plot_results(
    panels: dict[str, tuple[tuple[int, ...], list[dict[str, float]]]], path: str = FIGURE_PATH
) -> str:
    """Log-log plots of the time of both methods, one panel per experiment."""
    # TODO: draw time against size on log-log axes, one line per method.
    raise NotImplementedError("TODO: implement plot_results")


def print_table(label: str, values: tuple[int, ...], results: list[dict[str, float]]) -> None:
    print(
        f"{label:>10}{'NE ms':>10}{'GD ms':>10}{'GD iters':>10}{'NE R^2':>9}{'GD R^2':>9}{'GD/NE':>8}"
    )
    for value, r in zip(values, results):
        print(
            f"{value:>10,}{1000 * r['ne_seconds']:>10.3f}{1000 * r['gd_seconds']:>10.3f}"
            f"{r['gd_iters']:>10}{r['ne_r2']:>9.4f}{r['gd_r2']:>9.4f}"
            f"{r['gd_seconds'] / r['ne_seconds']:>8.2f}"
        )
    crossover = first_crossover(values, results)
    if crossover is None:
        print("No crossover: the Normal Equation (NE) is faster at the largest value.")
    else:
        print(f"In this run gradient descent (GD) is faster from {crossover:,} {label} on.")


def main() -> None:
    A_train, A_test, _, _ = make_data(SIZES[0])
    print(f"{SIZES[0]} examples: {len(A_train)} for training, {len(A_test)} for testing")
    try:
        results = [measure(n) for n in SIZES]
        print_table("examples", SIZES, results)
        print(f"Figure saved to {plot_results({'examples (10 features)': (SIZES, results)})}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
