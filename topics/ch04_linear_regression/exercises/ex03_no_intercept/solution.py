"""Solution for Chapter 4, Exercise 3: No Intercept (Medium).

``fit_intercept=False`` forces the line through the origin. The model with an intercept
can also choose an intercept of zero, so on the training data its best R^2 can never be
lower. How much is lost depends on the data:

* On the raw house sizes the loss is small. The line through (0, 0) misses the $50,000
  base price, and a steeper slope makes up for most of it.
* On the standardized size the loss is total. The line must now predict $0 for a house
  of average size, and no slope can fix that.
* When the features and the target are both centered, the best intercept is zero and
  nothing is lost.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import LinearRegression

FIGURE_PATH = "figures/generated/no_intercept_comparison.png"


def make_house_data(
    n_samples: int = 100, noise: float = 30_000.0, base_price: float = 50_000.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's house prices: ``y = 200 x + base_price + noise``, x in square feet."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) * 3000 + 500
    y = base_price + 200 * X.ravel() + noise * rng.randn(n_samples)
    return X, y


def standardize(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0)


def train(X: np.ndarray, y: np.ndarray, fit_intercept: bool) -> LinearRegression:
    """Gradient descent run to convergence, with or without an intercept.

    The learning rate is ``1 / lambda_max``, half the stability limit. That gives about 2e-7
    on the raw size and about 1 on the standardized size.
    """
    A = np.column_stack((np.ones(len(X)), X)) if fit_intercept else X
    lambda_max = np.linalg.eigvalsh(A.T @ A / len(X))[-1]
    model = LinearRegression(
        learning_rate=1 / lambda_max, n_iters=1000, fit_intercept=fit_intercept
    )
    return model.fit(X, y)


def compare(X: np.ndarray, y: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """``(slope, intercept, R^2)`` with and without an intercept, for one feature.

    With an intercept, gradient descent runs on the standardized feature and the line is
    converted back. On the raw size it would stop with the intercept still near zero (see
    the chapter), and the comparison would show nothing. Without an intercept there is only
    one weight, so the raw feature is fine; standardizing it would move the origin.
    """
    mu, sd = float(X.mean()), float(X.std())
    scaled = train(standardize(X), y, fit_intercept=True)
    slope = float(scaled.coef_[0]) / sd
    origin = train(X, y, fit_intercept=False)
    return {
        "with": (slope, scaled.intercept_ - slope * mu, scaled.score(standardize(X), y)),
        "without": (float(origin.coef_[0]), 0.0, origin.score(X, y)),
    }


def cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The data sets of the comparison."""
    X, y = make_house_data()
    return {
        "raw size": (X, y),
        "standardized size": (standardize(X), y),
        "standardized size, centered price": (standardize(X), y - y.mean()),
        "raw size, no base price": make_house_data(base_price=0.0),
    }


def plot_fits(path: str = FIGURE_PATH) -> str:
    """Both lines on the raw and on the standardized size."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    data = cases()
    for ax, name in zip(axes, ("raw size", "standardized size")):
        X, y = data[name]
        line = np.array([min(0.0, X.min()), X.max()])
        ax.scatter(X, y, s=14, alpha=0.5, color="0.4")
        for label, (slope, intercept, r2) in compare(X, y).items():
            ax.plot(line, slope * line + intercept, label=f"{label}: R^2 = {r2:.3f}")
        ax.plot(0, 0, "k+", ms=12)
        ax.set_title(name)
        ax.set_xlabel("size")
        ax.grid(True, alpha=0.3)
        ax.legend(title="intercept")
    axes[0].set_ylabel("price (dollars)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    print("Chapter 4, Exercise 3: No Intercept")
    print("100 houses, price = 200 * size + 50,000 + noise (unless noted)\n")
    print(f"{'':<35}{'with intercept':>30}{'without':>20}")
    print(f"{'data':<35}{'slope':>10}{'intercept':>11}{'R^2':>9}{'slope':>11}{'R^2':>9}")
    for name, (X, y) in cases().items():
        fits = compare(X, y)
        slope, intercept, r2 = fits["with"]
        intercept = round(intercept) + 0.0  # print 0 rather than -0
        slope_0, _, r2_0 = fits["without"]
        print(
            f"{name:<35}{slope:>10,.1f}{intercept:>11,.0f}{r2:>9.4f}{slope_0:>11,.1f}{r2_0:>9.4f}"
        )
    print(
        "\nWithout an intercept the model has one parameter fewer, so its training R^2 cannot be"
        "\nhigher. It can even be negative, which means worse than predicting the mean price."
        "\nDrop the intercept when the relationship passes through the origin for a known reason"
        "\n(zero input must give zero output) or when X and y are both centered."
    )
    print(f"Figure saved to {plot_fits()}")


if __name__ == "__main__":
    main()
