"""Solution for Chapter 5, Exercise 2: Sine Wave (Easy).

Fit polynomials of degree 1, 3, 5, 7 and 9 to noisy samples of sin(x) on
[0, 2 pi] and draw all five fits on one graph.

Training error cannot answer "which degree is best without overfitting",
because it never rises with the degree. Five-fold cross-validation estimates
the error on unseen points. Since we know the true curve here, we can also
measure each fit's distance from sin(x) directly.

The powers are standardized and solved with the normal equation: gradient
descent needs a very long run on columns as correlated as x^7 and x^9.
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, root_mean_squared_error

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
    return np.column_stack([np.asarray(x, dtype=float) ** d for d in range(1, degree + 1)])


def fit_and_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray, degree: int
) -> np.ndarray:
    """Fit a polynomial of the given degree and predict at ``x_new``."""
    scaler = StandardScaler().fit(polynomial_features(x_train, degree))
    model = LinearRegression().fit_normal_equation(
        scaler.transform(polynomial_features(x_train, degree)), y_train
    )
    return model.predict(scaler.transform(polynomial_features(x_new, degree)))


def cross_validated_rmse(
    x: np.ndarray, y: np.ndarray, degree: int, n_folds: int = 5, n_repeats: int = 20,
    random_state: int = 0,
) -> float:
    """RMSE of held-out predictions, averaged over random fold assignments.

    One random split is noisy, so the folds are redrawn ``n_repeats`` times.
    """
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(n_repeats):
        fold = rng.permutation(len(x)) % n_folds
        held_out = np.empty(len(x))
        for k in range(n_folds):
            test = fold == k
            held_out[test] = fit_and_predict(x[~test], y[~test], x[test], degree)
        scores.append(root_mean_squared_error(y, held_out))
    return float(np.mean(scores))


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


def main() -> list[dict]:
    x, y = make_sine_data()
    rows = compare_degrees(x, y)
    print(f"{len(x)} points from sin(x) + N(0, 0.1^2) on [0, 2 pi]")
    print(f"{'degree':>6} | {'train RMSE':>10} | {'CV RMSE':>8} | {'RMSE to sin(x)':>14}")
    for row in rows:
        print(f"{row['degree']:>6} | {row['train_rmse']:>10.4f} | {row['cv_rmse']:>8.4f} | "
              f"{row['true_rmse']:>14.4f}")
    best = min(rows, key=lambda row: row["cv_rmse"])
    print(f"\nLowest cross-validated error: degree {best['degree']}.")
    print("A straight line misses the wave and has large errors everywhere. Training error")
    print("keeps falling with the degree, but once the shape is matched the extra powers")
    print("only follow the noise, so the error on held-out points stops improving.")
    print(f"Saved {plot_fits(x, y, rows)}")
    return rows


if __name__ == "__main__":
    main()
