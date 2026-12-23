"""Solution for Chapter 5, Exercise 4: Residual Analysis (Medium).

Fit a line and a quadratic to the chapter's curved data and plot residuals
(actual minus predicted) against predictions. To put numbers on the pattern we
also average the residuals within five equal-sized groups of points, ordered by
prediction. Averages that swing from positive to negative and back are a U;
averages that all stay near zero are random scatter.
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, r2_score

FIGURE_PATH = "figures/generated/residual_analysis.png"


def make_curved_data(n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's data. ``RandomState(42)`` repeats its ``np.random.seed(42)`` stream."""
    rng = np.random.RandomState(42)
    x = rng.rand(n_samples) * 10 - 5
    return x, 2 * x**2 + 3 * x + 10 + rng.randn(n_samples) * 5


def fit_polynomial(
    x: np.ndarray, y: np.ndarray, degree: int, learning_rate: float = 0.1, n_iters: int = 2000
) -> np.ndarray:
    """Fit a polynomial on standardized powers of ``x`` and return its predictions."""
    X = np.column_stack([x**d for d in range(1, degree + 1)])
    X_scaled = StandardScaler().fit_transform(X)
    model = LinearRegression(learning_rate=learning_rate, n_iters=n_iters).fit(X_scaled, y)
    return model.predict(X_scaled)


def binned_residual_means(
    y_pred: np.ndarray, residuals: np.ndarray, n_bins: int = 5
) -> np.ndarray:
    """Mean residual in ``n_bins`` equal-sized groups, ordered by prediction."""
    order = np.argsort(y_pred)
    return np.array([residuals[group].mean() for group in np.array_split(order, n_bins)])


def plot_residuals(results: dict, path: str = FIGURE_PATH) -> str:
    """Residuals against predictions, one panel per model."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, result) in zip(axes, results.items()):
        ax.scatter(result["y_pred"], result["residuals"], s=20, alpha=0.7)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set(xlabel="predicted value", ylabel="residual", title=f"{name} fit")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict:
    x, y = make_curved_data()
    results = {}
    for name, degree in (("Linear", 1), ("Quadratic", 2)):
        y_pred = fit_polynomial(x, y, degree)
        residuals = y - y_pred
        results[name] = {
            "y_pred": y_pred,
            "residuals": residuals,
            "r2": float(r2_score(y, y_pred)),
            "bin_means": binned_residual_means(y_pred, residuals),
        }

    print(f"{len(y)} points from y = 2x^2 + 3x + 10 + N(0, 5^2)")
    for name, result in results.items():
        means = "  ".join(f"{value:+7.2f}" for value in result["bin_means"])
        print(f"{name:>9}: R^2 = {result['r2']:.4f}, residual std = "
              f"{result['residuals'].std():5.2f}, group means = {means}")
    print("\nLinear: the residuals are positive at both ends and negative in the middle, a U.")
    print("The line predicts too little at the ends and too much in the middle, so a")
    print("squared term is missing.")
    print("Quadratic: every group averages close to zero and the spread is close to the")
    print("noise level of 5, so nothing systematic is left to model.")
    print(f"Saved {plot_residuals(results)}")
    return results


if __name__ == "__main__":
    main()
