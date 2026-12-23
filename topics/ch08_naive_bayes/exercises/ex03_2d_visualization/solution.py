"""Solution for Chapter 8, Exercise 3: 2D Visualization (Medium).

Train Gaussian Naive Bayes on two heart disease features, maximum heart rate (thalach) and
ST depression (oldpeak). Plot the patients, the class probability as a heatmap with contour
lines, and the decision boundary. Do the same for logistic regression and compare.

For Naive Bayes the log-odds of the two classes are a quadratic function of the features:
the coefficient of ``x_i^2`` is ``(1 / var_0 - 1 / var_1) / 2``. The boundary is therefore
curved whenever the two classes have different variances. Logistic regression has no
``x_i^2`` term, so its boundary is always a straight line.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex03_2d_visualization/solution.py
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB, LogisticRegression, StandardScaler, load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES

PAIR = ("thalach", "oldpeak")
AXIS_LABELS = ("maximum heart rate (thalach)", "ST depression (oldpeak)")
FIGURE_PATH = "figures/generated/naive_bayes_2d_boundary.png"


def load_two_feature_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's split (labels 1 = disease), reduced to the two features in ``PAIR``."""
    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cols = [HEART_FEATURES.index(name) for name in PAIR]
    return X_train[:, cols], X_test[:, cols], y_train, y_test


class ScaledLogisticRegression:
    """Logistic regression that standardizes its inputs, so it accepts raw units."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScaledLogisticRegression:
        self.scaler = StandardScaler().fit(X)
        self.model = LogisticRegression(learning_rate=0.5, n_iters=2000, penalty=None)
        self.model.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(X))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.model.score(self.scaler.transform(X), y)


def quadratic_coefficients(model: GaussianNB) -> np.ndarray:
    """Coefficient of ``x_i^2`` in ``log P(1 | x) - log P(0 | x)`` for each feature."""
    return 0.5 * (1 / model.var_[0] - 1 / model.var_[1])


def plot_models(models: dict, X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH) -> str:
    """One panel per model: heatmap, contour lines, 0.5 boundary and patients."""
    import matplotlib.pyplot as plt

    pad = 0.06 * np.ptp(X, axis=0)
    lo, hi = X.min(axis=0) - pad, X.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250))
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    fig, axes = plt.subplots(
        1, len(models), figsize=(6 * len(models), 5), squeeze=False, layout="constrained"
    )
    for ax, (title, model) in zip(axes[0], models.items()):
        proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)
        heat = ax.pcolormesh(xx, yy, proba, cmap="RdBu_r", vmin=0, vmax=1, alpha=0.6)
        lines = ax.contour(
            xx, yy, proba, levels=[0.1, 0.3, 0.7, 0.9], colors="0.3", linewidths=0.8
        )
        ax.clabel(lines, fontsize=7)
        ax.contour(xx, yy, proba, levels=[0.5], colors="k", linewidths=2.5)
        ax.scatter(*X[y == 0].T, c="C0", marker="o", edgecolors="k", s=22, label="no disease")
        ax.scatter(*X[y == 1].T, c="C3", marker="^", edgecolors="k", s=22, label="disease")
        ax.set(xlabel=AXIS_LABELS[0], ylabel=AXIS_LABELS[1], title=title)
        ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(heat, ax=axes[0].tolist(), label="P(disease)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict[str, float]:
    X_train, X_test, y_train, y_test = load_two_feature_split()
    models = {
        "Naive Bayes": GaussianNB().fit(X_train, y_train),
        "Logistic regression": ScaledLogisticRegression().fit(X_train, y_train),
    }
    accuracy = {name: model.score(X_test, y_test) for name, model in models.items()}
    for name, value in accuracy.items():
        print(f"{name:<20} test accuracy {value:.4f}")
    nb = models["Naive Bayes"]
    print("\nfeature | std, no disease | std, disease | x^2 coefficient in the log-odds")
    for i, name in enumerate(PAIR):
        print(
            f"{name:<7} | {nb.var_[0, i] ** 0.5:>15.3f} | {nb.var_[1, i] ** 0.5:>12.3f} | "
            f"{quadratic_coefficients(nb)[i]:.5f}"
        )
    print("\nST depression varies much more among the sick patients, so its x^2 coefficient is")
    print("large and the Naive Bayes boundary bends. Logistic regression draws a straight line.")
    print(f"Figure saved to {plot_models(models, X_test, y_test)}")
    return accuracy


if __name__ == "__main__":
    main()
