"""Solution for Chapter 3, Exercise 4: Scaling Experiment (Medium).

Batch, stochastic and mini-batch gradient descent run on 100 to 100,000 examples, and
the clock stops when the full-data cost falls below a threshold.

Two details make the timing fair:

* The cost is checked during an epoch, not only at its end. On 100,000 examples SGD
  crosses a loose threshold long before its first epoch is over, so timing whole
  epochs would charge it for work it does not need.
* The checks themselves read the whole data set, so they are left out of the clock.

A threshold is a fixed excess over the lowest possible cost ``J*`` of the data set
(from least squares), because ``J*`` differs a little from one sample to the next.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    A = np.column_stack((np.ones(len(y)), X))
    n_samples = len(y)
    full_batch = batch_size is None or batch_size >= n_samples
    step = n_samples if full_batch else int(batch_size)  # type: ignore[arg-type]
    rng = np.random.default_rng(random_state)
    weights = np.zeros(A.shape[1])
    if cost(A, y, weights) <= target:
        return 0.0, 0

    seconds, updates, next_check = 0.0, 0, 1
    start = time.perf_counter()
    while True:
        order = None if full_batch else rng.permutation(n_samples)
        for first in range(0, n_samples, step):
            if order is None:
                A_b, y_b = A, y
            else:
                idx = order[first : first + step]
                A_b, y_b = A[idx], y[idx]
            weights -= learning_rate * (A_b.T @ (A_b @ weights - y_b)) / len(y_b)
            updates += 1
            if updates >= next_check or updates >= max_updates:
                seconds += time.perf_counter() - start  # stop the clock for the check
                if cost(A, y, weights) <= target:
                    return seconds, updates
                if updates >= max_updates:
                    return float("nan"), max_updates
                next_check = max(updates + 1, int(1.05 * updates))
                start = time.perf_counter()


def run_experiment(
    sizes: tuple[int, ...] = SIZES, repeats: int = 3, max_updates: int = 20_000
) -> dict[tuple[str, str], list[tuple[float, int]]]:
    """Median time and update count for every (threshold, method), one entry per size."""
    results: dict[tuple[str, str], list[tuple[float, int]]] = {
        (level, method): [] for level in THRESHOLDS for method in BATCH_SIZES
    }
    for n in sizes:
        X, y = make_data(n)
        j_star = optimal_cost(X, y)
        for level, excess in THRESHOLDS.items():
            for method, batch_size in BATCH_SIZES.items():
                # The same seed each time: the repeats only smooth out timer noise.
                runs = [
                    time_to_cost(
                        X, y, j_star + excess, batch_size, max_updates=max_updates, random_state=0
                    )
                    for _ in range(repeats)
                ]
                seconds = float(np.median([r[0] for r in runs]))
                results[level, method].append((seconds, runs[0][1]))
    return results


def scaling_exponent(sizes: tuple[int, ...], seconds: list[float]) -> float:
    """Slope of log(time) against log(size): 0 is flat, 1 is proportional to size."""
    n, t = np.asarray(sizes, dtype=float), np.asarray(seconds, dtype=float)
    ok = np.isfinite(t) & (t > 0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(n[ok]), np.log(t[ok]), 1)[0])


def plot_results(
    sizes: tuple[int, ...],
    results: dict[tuple[str, str], list[tuple[float, int]]],
    path: str = FIGURE_PATH,
) -> str:
    """One log-log panel of time against data set size per threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (level, excess) in zip(axes, THRESHOLDS.items()):
        for method in BATCH_SIZES:
            ax.loglog(sizes, [r[0] for r in results[level, method]], "o-", label=method)
        ax.set_title(f"{level} threshold: J* + {excess}")
        ax.set_xlabel("examples")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("seconds to reach the threshold")
    axes[0].legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    print("Chapter 3, Exercise 4: Scaling Experiment")
    print("Time to a fixed cost threshold, learning rate 0.01 for every method")
    results = run_experiment()
    for level, excess in THRESHOLDS.items():
        print(f"\n{level} threshold, J* + {excess}: milliseconds (updates)")
        print(f"{'method':<16}" + "".join(f"{n:>17,}" for n in SIZES) + f"{'slope':>8}")
        for method in BATCH_SIZES:
            runs = results[level, method]
            cells = [
                f"{1000 * s:.2f} ({u:,})" if np.isfinite(s) else "not reached" for s, u in runs
            ]
            slope = scaling_exponent(SIZES, [s for s, _ in runs])
            print(f"{method:<16}" + "".join(f"{c:>17}" for c in cells) + f"{slope:>8.2f}")

    print(
        "\nThe number of updates to a threshold hardly depends on the data set size. A batch"
        "\nupdate reads every row, so batch descent slows down as the data grows. An SGD or"
        "\nmini-batch update reads a fixed number of rows, so the time stays nearly flat (what"
        "\nis left comes from shuffling the row indices once per epoch)."
        "\nThe threshold matters: at this constant learning rate SGD bounces around the"
        "\nminimum at a cost above the tight threshold, and dips below it late or never."
    )
    print(f"Figure saved to {plot_results(SIZES, results)}")


if __name__ == "__main__":
    main()
