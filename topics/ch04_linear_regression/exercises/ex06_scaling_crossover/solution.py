"""Solution for Chapter 4, Exercise 6: Scaling Crossover (Hard).

For 100 to 100,000 examples with 10 features, both methods are timed until the test R^2
reaches 0.90. Gradient descent gets exactly as many iterations as it needs: they are
counted first, and then a run of that length is timed.

What the chapter's tip box predicts: with ``m`` rows and ``n`` features the Normal
Equation costs ``O(m n^2)`` to form ``X^T X`` and ``O(n^3)`` to solve, and one gradient
descent iteration costs ``O(m n)``. With ``n`` fixed at 10 both are linear in ``m``, so more
rows give neither method a growing advantage. More features do favor gradient descent,
which the second experiment shows.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import StandardScaler, r2_score, train_test_split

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
    return np.linalg.solve(A.T @ A, A.T @ y)


def gradient_descent(
    A: np.ndarray, y: np.ndarray, n_iters: int, learning_rate: float = 0.1
) -> np.ndarray:
    """The chapter's ``fit`` loop, without a cost history that would slow it down."""
    weights = np.zeros(A.shape[1])
    for _ in range(n_iters):
        weights -= learning_rate * (A.T @ (A @ weights - y)) / len(y)
    return weights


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
    weights = np.zeros(A.shape[1])
    for iteration in range(1, max_iters + 1):
        weights -= learning_rate * (A.T @ (A @ weights - y)) / len(y)
        if r2_score(y_test, A_test @ weights) >= target:
            return iteration
    return None


def median_seconds(task: Callable[[], object], repeats: int) -> float:
    """Median wall time of ``task`` after one untimed warm-up call."""
    task()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        task()
        seconds.append(time.perf_counter() - start)
    return float(np.median(seconds))


def measure(n_samples: int, n_features: int = 10, repeats: int = 15) -> dict[str, float]:
    """Times, iteration count and test R^2 of both methods on one data set."""
    A, A_test, y, y_test = make_data(n_samples, n_features)
    n_iters = iterations_needed(A, y, A_test, y_test)
    if n_iters is None:
        raise RuntimeError(f"gradient descent did not reach R^2 = {TARGET_R2}")
    return {
        "ne_seconds": median_seconds(lambda: normal_equation(A, y), repeats),
        "gd_seconds": median_seconds(lambda: gradient_descent(A, y, n_iters), repeats),
        "gd_iters": n_iters,
        "ne_r2": float(r2_score(y_test, A_test @ normal_equation(A, y))),
        "gd_r2": float(r2_score(y_test, A_test @ gradient_descent(A, y, n_iters))),
    }


def first_crossover(values: tuple[int, ...], results: list[dict[str, float]]) -> int | None:
    """Smallest value from which gradient descent stays faster to the end, or None."""
    crossover = None
    for value, r in zip(values, results):
        if r["gd_seconds"] >= r["ne_seconds"]:
            crossover = None
        elif crossover is None:
            crossover = value
    return crossover


def plot_results(
    panels: dict[str, tuple[tuple[int, ...], list[dict[str, float]]]], path: str = FIGURE_PATH
) -> str:
    """Log-log plots of the time of both methods, one panel per experiment."""
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.5), squeeze=False)
    for ax, (label, (values, results)) in zip(axes[0], panels.items()):
        ax.loglog(values, [r["ne_seconds"] for r in results], "o-", label="Normal Equation")
        ax.loglog(values, [r["gd_seconds"] for r in results], "s-", label="gradient descent")
        ax.set_xlabel(label)
        ax.set_ylabel(f"seconds to test R^2 = {TARGET_R2}")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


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
    print("Chapter 4, Exercise 6: Scaling Crossover")
    print(f"Time to a test R^2 of {TARGET_R2} on standardized features, learning rate 0.1")

    print("\n10 features, growing number of examples")
    by_size = [measure(n) for n in SIZES]
    print_table("examples", SIZES, by_size)

    n_features = (10, 100, 400, 1_000)
    print("\n5,000 examples, growing number of features")
    by_features = [measure(5_000, d, repeats=3) for d in n_features]
    print_table("features", n_features, by_features)

    print(
        "\nWith 10 features both methods cost time proportional to the number of rows, so adding"
        "\nrows does not decide the race; constant factors and the machine do. The number of"
        "\nfeatures is what makes the Normal Equation expensive: O(m n^2) + O(n^3) against"
        "\nO(m n) for each gradient descent iteration."
    )
    panels = {
        "examples (10 features)": (SIZES, by_size),
        "features (5,000 examples)": (n_features, by_features),
    }
    print(f"Figure saved to {plot_results(panels)}")


if __name__ == "__main__":
    main()
