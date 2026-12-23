"""Solution for Chapter 5, Exercise 6: Interaction Terms (Hard).

Data from ``y = 5 x1 + 3 x2 + 2 x1 x2 + noise`` is fitted with and without the
product column ``x1 * x2``.

What the missing column does to the other coefficients depends on where the
features are centered. Near ``x2 = m2`` the slope of ``y`` in ``x1`` is
``5 + 2 m2``. If both features average zero, the product is almost uncorrelated
with them and the main effects stay close to 5 and 3. If they average 2, the
smaller model absorbs the interaction and reports about 9 and 7.
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LinearRegression, r2_score

TRUE_COEF = np.array([5.0, 3.0, 2.0])  # x1, x2, x1 * x2
FIGURE_PATH = "figures/generated/interaction_terms_residuals.png"


def make_interaction_data(
    n_samples: int = 200, feature_mean: float = 0.0, noise: float = 1.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian features with the given mean, and the target above."""
    rng = np.random.default_rng(random_state)
    X = feature_mean + rng.standard_normal((n_samples, 2))
    y = add_interaction(X) @ TRUE_COEF + rng.normal(0.0, noise, n_samples)
    return X, y


def add_interaction(X: np.ndarray) -> np.ndarray:
    """Append the column ``x1 * x2``."""
    return np.column_stack((X, X[:, 0] * X[:, 1]))


def compare_models(X: np.ndarray, y: np.ndarray, n_iters: int = 5000) -> dict:
    """Fit both models by gradient descent; return coefficients, R^2 and residuals."""
    results = {}
    for name, design in (("without", X), ("with", add_interaction(X))):
        model = LinearRegression(learning_rate=0.03, n_iters=n_iters).fit(design, y)
        y_pred = model.predict(design)
        results[name] = {
            "coef": model.coef_,
            "intercept": model.intercept_,
            "r2": float(r2_score(y, y_pred)),
            "y_pred": y_pred,
            "residuals": y - y_pred,
        }
    return results


def plot_residuals(X: np.ndarray, results: dict, path: str = FIGURE_PATH) -> str:
    """Residuals against predictions, colored by the sign of ``x1 * x2``."""
    import matplotlib.pyplot as plt

    positive = X[:, 0] * X[:, 1] > 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (name, result) in zip(axes, results.items()):
        for mask, label in ((positive, "x1 x2 > 0"), (~positive, "x1 x2 < 0")):
            ax.scatter(result["y_pred"][mask], result["residuals"][mask], s=18, label=label)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set(xlabel="predicted value", ylabel="residual", title=f"{name} the interaction term")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict:
    print("y = 5 x1 + 3 x2 + 2 x1 x2 + N(0, 1)")
    all_results = {}
    for mean in (0.0, 2.0):
        X, y = make_interaction_data(feature_mean=mean)
        results = all_results[mean] = compare_models(X, y)
        print(f"\nFeatures with mean {mean:g}:")
        for name, result in results.items():
            # The part of the product that x1 and x2 cannot mimic: center them first.
            product = (X[:, 0] - mean) * (X[:, 1] - mean)
            product_corr = np.corrcoef(result["residuals"], product)[0, 1]
            print(f"  {name:>7} interaction: R^2 = {result['r2']:.4f}, "
                  f"coef = {np.round(result['coef'], 2)}, "
                  f"corr(residual, centered product) = {product_corr:+.2f}")
        if mean == 0.0:
            path = plot_residuals(X, results)

    print("\nThe second model wins because no weighted sum of x1 and x2 can produce their")
    print("product; that part stays in the first model's residuals.")
    print("With features centered on zero, both models put the main effects near 5 and 3.")
    print("With features centered on 2, the first model reports something close to the")
    print("average slopes (5 + 2*2 = 9 and 3 + 2*2 = 7). Adding the term brings the main")
    print("effects back near 5 and 3, their values where the other feature is zero.")
    print(f"Saved {path}")
    return all_results


if __name__ == "__main__":
    main()
