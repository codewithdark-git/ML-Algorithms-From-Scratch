"""Starter for Chapter 5, Exercise 2: Sine Wave.

Fit polynomials of degree 1, 3, 5, 7 and 9 to noisy samples of sin(x) and decide
which degree follows the wave best without overfitting. The data, the table and
the plot are provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 2 --variant starter
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, root_mean_squared_error  # noqa: F401

DEGREES = (1, 3, 5, 7, 9)
FIGURE_PATH = "figures/generated/sine_wave_polynomials.png"


def make_sine_data(
    n_samples: int = 100, noise: float = 0.1, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``x`` uniform on [0, 2 pi] (sorted) and ``y = sin(x) + noise``."""
    rng = np.random.default_rng(random_state)
    x = np.sort(rng.uniform(0, 2 * np.pi, n_samples))
    return x, np.sin(x) + rng.normal(0.0, noise, n_samples)


def polynomial_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Return the columns ``x, x^2, ..., x^degree``."""
    # TODO 1. Build the columns x, x^2, ..., x^degree with np.column_stack.
    raise NotImplementedError("TODO 1: write polynomial_features")


def fit_and_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray, degree: int
) -> np.ndarray:
    """Fit a polynomial of the given degree and predict at ``x_new``."""
    # TODO 2. Standardize the training powers and fit LinearRegression with
    #         fit_normal_equation. Scale the powers of x_new with the same scaler, then predict.
    raise NotImplementedError("TODO 2: write fit_and_predict")


def cross_validated_rmse(
    x: np.ndarray, y: np.ndarray, degree: int, n_folds: int = 5, n_repeats: int = 20,
    random_state: int = 0,
) -> float:
    """RMSE of held-out predictions, averaged over random fold assignments.

    One random split is noisy, so the folds are redrawn ``n_repeats`` times.
    """
    # TODO 3. Give every point a fold number, predict each fold with a model fitted on the
    #         other folds, and return the RMSE of those held-out predictions (average it over
    #         n_repeats random fold assignments).
    raise NotImplementedError("TODO 3: write cross_validated_rmse")


def compare_degrees(x: np.ndarray, y: np.ndarray, degrees=DEGREES) -> list[dict]:
    """Training, cross-validated and true-curve RMSE for each degree."""
    grid = np.linspace(x.min(), x.max(), 200)
    rows = []
    for degree in degrees:
        curve = fit_and_predict(x, y, grid, degree)
        rows.append({
            "degree": degree,
            "train_rmse": float(root_mean_squared_error(y, fit_and_predict(x, y, x, degree))),
            "cv_rmse": cross_validated_rmse(x, y, degree),
            "true_rmse": float(root_mean_squared_error(np.sin(grid), curve)),
            "grid": grid,
            "curve": curve,
        })
    return rows


def plot_fits(x: np.ndarray, y: np.ndarray, rows: list[dict], path: str = FIGURE_PATH) -> str:
    """Draw the data, sin(x) and every fitted polynomial on one graph."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=20, color="0.4", label="data")
    ax.plot(rows[0]["grid"], np.sin(rows[0]["grid"]), "k--", lw=2, label="sin(x)")
    for row in rows:
        ax.plot(row["grid"], row["curve"], lw=1.6, label=f"degree {row['degree']}")
    ax.set(xlabel="x", ylabel="y", title="Polynomial fits to a noisy sine wave")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    x, y = make_sine_data()
    print(f"{len(x)} noisy points from sin(x), x from {x.min():.2f} to {x.max():.2f}")
    print(f"Cubic features of x = 2: {polynomial_features(np.array([2.0]), 3)[0]}")
    rows = compare_degrees(x, y)
    for row in rows:
        print(f"degree {row['degree']}: train RMSE {row['train_rmse']:.4f}, "
              f"cross-validated RMSE {row['cv_rmse']:.4f}")
    print(f"Saved {plot_fits(x, y, rows)}")
    # TODO 4: which column answers the question, and which degree does it pick?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
