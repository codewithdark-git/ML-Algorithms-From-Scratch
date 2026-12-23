"""Solution for Chapter 7, Exercise 6: Nonlinear Decision Boundary (Hard).

Two concentric rings cannot be separated by a straight line, so logistic regression on
``(x1, x2)`` does little better than guessing. After adding ``x1^2``, ``x1 x2`` and
``x2^2`` the model is still linear in its inputs, but its boundary is now a quadratic
curve in the original plane, here close to a circle, and that separates the rings.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex06_nonlinear_boundary/solution.py
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import (
    LogisticRegression,
    PolynomialFeatures,
    StandardScaler,
    train_test_split,
)

FIGURE_PATH = "figures/generated/nonlinear_decision_boundary.png"


def make_circles(
    n_samples: int = 400, noise: float = 0.1, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Class 1 on a ring of radius 0.5, class 0 on a ring of radius 1, noisy radii."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    radius = np.where(y == 1, 0.5, 1.0) + noise * rng.standard_normal(n_samples)
    angle = rng.uniform(0, 2 * np.pi, n_samples)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]), y


class PolynomialLogisticRegression:
    """Polynomial features of a given degree, standardized, then logistic regression."""

    def __init__(self, degree: int = 1, learning_rate: float = 0.5, n_iters: int = 2000):
        self.poly = PolynomialFeatures(degree=degree, include_bias=False)
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            learning_rate=learning_rate, n_iters=n_iters, penalty=None
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> PolynomialLogisticRegression:
        self.model.fit(self.scaler.fit_transform(self.poly.fit_transform(X)), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(inner ring) for every row."""
        return self.model.predict_proba(self.scaler.transform(self.poly.transform(X)))[:, 1]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.predict_proba(X) >= 0.5) == (y == 1)))


def plot_boundaries(
    models: dict[str, PolynomialLogisticRegression],
    X: np.ndarray,
    y: np.ndarray,
    path: str = FIGURE_PATH,
) -> str:
    """One panel per model with P(inner ring) shaded and the 0.5 contour in black."""
    import matplotlib.pyplot as plt

    limit = np.abs(X).max() * 1.1
    xx, yy = np.meshgrid(np.linspace(-limit, limit, 200), np.linspace(-limit, limit, 200))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 5), squeeze=False)
    for ax, (title, model) in zip(axes[0], models.items()):
        proba = model.predict_proba(grid).reshape(xx.shape)
        ax.contourf(xx, yy, proba, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.5)
        if proba.min() < 0.5 < proba.max():
            ax.contour(xx, yy, proba, levels=[0.5], colors="k", linewidths=2)
        ax.scatter(*X[y == 0].T, c="C0", marker="o", edgecolors="k", s=25, label="outer ring")
        ax.scatter(*X[y == 1].T, c="C3", marker="^", edgecolors="k", s=25, label="inner ring")
        ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
        ax.set_title(f"{title}, test accuracy {model.score(X, y):.2f}")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict[str, float]:
    X, y = make_circles()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    raw = PolynomialLogisticRegression(degree=1).fit(X_train, y_train)
    poly = PolynomialLogisticRegression(degree=2).fit(X_train, y_train)
    raw_acc, poly_acc = raw.score(X_test, y_test), poly.score(X_test, y_test)
    print(f"{len(y_train)} training and {len(y_test)} test points, two balanced classes")
    print(f"Raw features x1, x2:             test accuracy {raw_acc:.4f}")
    print(f"With x1^2, x1 x2 and x2^2 added: test accuracy {poly_acc:.4f}")
    names = ("x1", "x2", "x1^2", "x1 x2", "x2^2")
    weights = poly.model.coef_ / poly.scaler.scale_  # per unit of the unscaled feature
    print("Weights:", ", ".join(f"{n} {w:.1f}" for n, w in zip(names, weights)))
    print("The two square terms get the largest weights, both negative: the farther a point is")
    print("from the center, the less likely it belongs to the inner ring.")
    path = plot_boundaries({"Raw features": raw, "Degree 2": poly}, X_test, y_test)
    print(f"Figure saved to {path}")
    return {"raw": raw_acc, "poly": poly_acc}


if __name__ == "__main__":
    main()
