"""Solution for Chapter 6, Exercise 1: Ridge Alpha Sweep (Easy).

Generate 30 points from a degree-3 polynomial, fit degree-10 polynomials with
Ridge for the book's lambda in {0.01, 0.1, 1, 10, 100}, and plot all five
curves on one graph.

The book minimizes ``||Xw - y||^2 / (2m) + lambda ||w||^2``. ``RidgeRegression``
uses scikit-learn's scale, ``||Xw - y||^2 + alpha ||w||^2``, so the same model
needs ``alpha = 2 m lambda``. Every fit uses ``fit_normal_equation`` (the book's
``fit_ridge_closed()``), which is exact and cannot diverge at lambda = 100.
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import PolynomialFeatures, RidgeRegression, StandardScaler, r2_score

LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
FIGURE_PATH = "figures/generated/ridge_alpha_sweep.png"


def true_function(x: np.ndarray) -> np.ndarray:
    """The degree-3 polynomial the data comes from."""
    return 2 * x**3 - 3 * x**2 + 5 * x + 10


def make_cubic_data(
    n_samples: int = 30, noise: float = 10.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``x`` uniform in [-3, 3] and ``y = true_function(x) + noise``."""
    rng = np.random.default_rng(random_state)
    x = rng.uniform(-3, 3, n_samples)
    return x, true_function(x) + rng.normal(0.0, noise, n_samples)


def lambda_to_alpha(lam: float, n_samples: int) -> float:
    """Convert the book's lambda to the ``alpha`` of ``RidgeRegression``."""
    return 2 * n_samples * lam


def make_design(x: np.ndarray, degree: int = 10) -> np.ndarray:
    """Polynomial features ``x, x^2, ..., x^degree`` (no bias column)."""
    return PolynomialFeatures(degree=degree, include_bias=False).fit_transform(x.reshape(-1, 1))


def fit_ridge_sweep(
    x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, lambdas=LAMBDAS, degree: int = 10
) -> list[dict]:
    """Fit one closed-form Ridge model per lambda on standardized polynomial features.

    Each returned row holds ``lam``, ``alpha``, ``coef``, ``train_r2``, ``coef_norm``,
    ``curve`` (predictions on ``x_eval``) and ``true_rmse`` (distance of that curve from
    the noiseless polynomial).
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(make_design(x, degree))
    X_eval = scaler.transform(make_design(x_eval, degree))
    rows = []
    for lam in lambdas:
        alpha = lambda_to_alpha(lam, len(y))
        model = RidgeRegression(alpha=alpha).fit_normal_equation(X, y)
        curve = model.predict(X_eval)
        rows.append({
            "lam": lam,
            "alpha": alpha,
            "coef": model.coef_,
            "train_r2": float(r2_score(y, model.predict(X))),
            "coef_norm": float(np.linalg.norm(model.coef_)),
            "curve": curve,
            "true_rmse": float(np.sqrt(np.mean((curve - true_function(x_eval)) ** 2))),
        })
    return rows


def plot_sweep(x, y, x_eval, rows, path_lambdas, paths, path: str = FIGURE_PATH) -> str:
    """The five fitted curves on one axis, and the coefficient paths beside it."""
    import matplotlib.pyplot as plt

    fig, (ax, ax_path) = plt.subplots(1, 2, figsize=(13, 5))
    ax.scatter(x, y, color="black", s=25, label="data")
    ax.plot(x_eval, true_function(x_eval), "k--", lw=2, label="true degree 3")
    for row in rows:
        ax.plot(x_eval, row["curve"], lw=1.8, label=f"lambda = {row['lam']:g}")
    ax.set(xlabel="x", ylabel="y", title="Degree-10 Ridge fits")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for j in range(paths.shape[1]):
        ax_path.semilogx(path_lambdas, paths[:, j], lw=1, label=f"x^{j + 1}")
    ax_path.axhline(0, color="k", lw=0.5)
    ax_path.set(xlabel="lambda (log scale)", ylabel="coefficient (standardized features)",
                title="Ridge coefficient paths")
    ax_path.legend(fontsize=7, ncol=2)
    ax_path.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    x, y = make_cubic_data()
    x_eval = np.linspace(x.min(), x.max(), 200)
    rows = fit_ridge_sweep(x, y, x_eval)

    print(f"{len(y)} points from y = 2x^3 - 3x^2 + 5x + 10 + N(0, 10^2), degree-10 Ridge")
    print(f"{'lambda':>8} | {'alpha':>6} | {'train R^2':>9} | {'||w||':>7} | "
          f"{'RMSE to true curve':>18}")
    for row in rows:
        print(f"{row['lam']:>8g} | {row['alpha']:>6g} | {row['train_r2']:>9.4f} | "
              f"{row['coef_norm']:>7.2f} | {row['true_rmse']:>18.2f}")

    best = min(rows, key=lambda row: row["true_rmse"])
    print(f"\nClosest to the true curve: lambda = {best['lam']:g}")
    too_smooth = [row["lam"] for row in rows
                  if row["lam"] > best["lam"] and row["true_rmse"] > 2 * best["true_rmse"]]
    if too_smooth:
        print(f"Too smooth (error more than twice the best) from lambda = {min(too_smooth):g}")
    print("As lambda grows the weights shrink and the curve flattens toward the mean of y.")

    path_lambdas = np.logspace(-5, 2, 40)
    paths = np.array([row["coef"] for row in fit_ridge_sweep(x, y, x_eval, path_lambdas)])
    print(f"Saved {plot_sweep(x, y, x_eval, rows, path_lambdas, paths)}")
    return rows


if __name__ == "__main__":
    main()
