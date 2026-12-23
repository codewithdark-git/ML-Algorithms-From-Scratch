"""Starter for Chapter 3, Exercise 4: Scaling Experiment (Medium).

Time batch, stochastic and mini-batch gradient descent until the full-data cost falls below
a threshold, for 100 to 100,000 examples. Check the cost during an epoch, not only at its
end, and keep the checks out of the measured time.

Run from the repository root:
    python topics/ch03_gradient_descent/exercises/ex04_scaling_experiment/starter.py
"""

from __future__ import annotations

import time  # noqa: F401  (needed for time.perf_counter in time_to_cost)

import numpy as np

FIGURE_PATH = "figures/generated/scaling_experiment.png"
SIZES = (100, 1_000, 10_000, 100_000)
THRESHOLDS = {"loose": 0.1, "tight": 0.0005}  # excess cost over J*
BATCH_SIZES: dict[str, int | None] = {"batch": None, "SGD": 1, "mini-batch (32)": 32}


def make_data(n_samples: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Five standard normal features, known weights, noise standard deviation 0.5."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 5))
    y = 1.0 + X @ np.array([1.5, -1.0, 0.5, 0.8, -0.3]) + 0.5 * rng.standard_normal(n_samples)
    return X, y


def cost(A: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """``J = MSE / 2``; ``A`` already contains the column of ones."""
    errors = A @ weights - y
    return float(errors @ errors / (2 * len(y)))


def optimal_cost(X: np.ndarray, y: np.ndarray) -> float:
    """Lowest achievable cost ``J*``, from the least-squares weights."""
    A = np.column_stack((np.ones(len(y)), X))
    return cost(A, y, np.linalg.lstsq(A, y, rcond=None)[0])


def time_to_cost(
    X: np.ndarray,
    y: np.ndarray,
    target: float,
    batch_size: int | None = None,
    learning_rate: float = 0.01,
    max_updates: int = 20_000,
    random_state: int | None = None,
) -> tuple[float, int]:
    """Seconds and weight updates until the full-data cost is at most ``target``.

    ``batch_size=None`` is batch descent. The cost is checked after each of the first 20
    updates and then every time the update count has grown by 5%. Returns
    ``(nan, max_updates)`` when the target is not reached.
    """
    # TODO: write the mini-batch loop on np.column_stack((np.ones(len(y)), X)), with a
    #       fresh permutation per epoch unless the batch is the full data set.
    # TODO: after an update that is due for a check, stop the clock, compute the cost, and
    #       return (seconds, updates) once it is at most target.
    # TODO: return (float('nan'), max_updates) when max_updates is reached.
    raise NotImplementedError("TODO: implement time_to_cost")


def run_experiment(
    sizes: tuple[int, ...] = SIZES, repeats: int = 3, max_updates: int = 20_000
) -> dict[tuple[str, str], list[tuple[float, int]]]:
    """Median time and update count for every (threshold, method), one entry per size."""
    # TODO: for every size, threshold and method call time_to_cost with the target
    #       optimal_cost(X, y) + excess, repeat it, and keep the median time.
    raise NotImplementedError("TODO: implement run_experiment")


def scaling_exponent(sizes: tuple[int, ...], seconds: list[float]) -> float:
    """Slope of log(time) against log(size): 0 is flat, 1 is proportional to size."""
    # TODO: drop sizes that were not reached (nan), then return the slope of a straight
    #       line through log(time) against log(size), e.g. from np.polyfit.
    raise NotImplementedError("TODO: implement scaling_exponent")


def plot_results(
    sizes: tuple[int, ...],
    results: dict[tuple[str, str], list[tuple[float, int]]],
    path: str = FIGURE_PATH,
) -> str:
    """One log-log panel of time against data set size per threshold."""
    # TODO: draw one log-log panel per threshold with one line per method.
    raise NotImplementedError("TODO: implement plot_results")


def main() -> None:
    X, y = make_data(1_000)
    j_star = optimal_cost(X, y)
    print(f"1,000 examples: lowest possible cost J* = {j_star:.4f}")
    try:
        # Try one data set first, then the whole experiment.
        for name, batch_size in BATCH_SIZES.items():
            seconds, updates = time_to_cost(X, y, j_star + 0.1, batch_size, random_state=0)
            print(f"{name:<16} {1000 * seconds:8.2f} ms, {updates} updates")
        results = run_experiment()
        for (level, method), runs in results.items():
            slope = scaling_exponent(SIZES, [s for s, _ in runs])
            print(f"{level:<6} {method:<16} time grows like n^{slope:.2f}")
        print(f"Figure saved to {plot_results(SIZES, results)}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
