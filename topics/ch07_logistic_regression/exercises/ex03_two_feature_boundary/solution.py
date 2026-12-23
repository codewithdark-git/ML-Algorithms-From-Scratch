"""Solution for Chapter 7, Exercise 3: Two-Feature Decision Boundary (Medium).

Train logistic regression on two heart disease features, maximum heart rate (thalach) and
ST depression (oldpeak), plot the patients and the decision boundary, and compare the test
accuracy with the model that sees all 13 features.

The boundary is where ``P(disease) = 0.5``, that is where ``b + w1 z1 + w2 z2 = 0`` in
standardized units ``z = (x - mean) / std``. Solving for the second feature gives a
straight line, which is why logistic regression is called a linear classifier.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex03_two_feature_boundary/solution.py
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import LogisticRegression, StandardScaler, load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES

PAIR = ("thalach", "oldpeak")
AXIS_LABELS = ("maximum heart rate (thalach)", "ST depression (oldpeak)")
FIGURE_PATH = "figures/generated/two_feature_decision_boundary.png"


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def fit_scaled(
    X_train: np.ndarray, y_train: np.ndarray, n_iters: int = 2000
) -> tuple[StandardScaler, LogisticRegression]:
    """Standardize on the training rows and fit unregularized logistic regression."""
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.5, n_iters=n_iters, penalty=None)
    return scaler, model.fit(scaler.transform(X_train), y_train)


def boundary_line(
    scaler: StandardScaler, model: LogisticRegression, x1: np.ndarray
) -> np.ndarray:
    """Values of the second feature (raw units) on the P = 0.5 line at ``x1`` (raw units)."""
    w1, w2 = model.coef_
    if w2 == 0:
        raise ValueError("the boundary is vertical: the second feature has weight 0")
    z1 = (np.asarray(x1) - scaler.mean_[0]) / scaler.scale_[0]
    z2 = -(model.intercept_ + w1 * z1) / w2
    return z2 * scaler.scale_[1] + scaler.mean_[1]


def plot_boundary(
    X: np.ndarray,
    y: np.ndarray,
    scaler: StandardScaler,
    model: LogisticRegression,
    path: str = FIGURE_PATH,
) -> str:
    """Scatter two raw features, shade P(disease) and draw the 0.5 line."""
    import matplotlib.pyplot as plt

    a, b = X[:, 0], X[:, 1]
    pad_a, pad_b = 0.05 * np.ptp(a), 0.08 * np.ptp(b)
    xx, yy = np.meshgrid(
        np.linspace(a.min() - pad_a, a.max() + pad_a, 200),
        np.linspace(b.min() - pad_b, b.max() + pad_b, 200),
    )
    grid = scaler.transform(np.column_stack([xx.ravel(), yy.ravel()]))
    proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    shades = ax.contourf(xx, yy, proba, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.5)
    fig.colorbar(shades, ax=ax, label="P(disease)")
    ends = xx[0, [0, -1]]
    ax.plot(ends, boundary_line(scaler, model, ends), "k-", lw=2, label="P = 0.5")
    for label, color, marker, text in ((0, "C0", "o", "no disease"), (1, "C3", "^", "disease")):
        points = X[y == label]
        ax.scatter(*points.T, c=color, marker=marker, edgecolors="k", s=28, label=text)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(AXIS_LABELS[0])
    ax.set_ylabel(AXIS_LABELS[1])
    ax.set_title("Logistic regression on two features, test patients")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict:
    X_train, X_test, y_train, y_test = load_heart_split()
    pair = [HEART_FEATURES.index(name) for name in PAIR]
    results = {}
    for name, cols in (("two", pair), ("all", list(range(X_train.shape[1])))):
        scaler, model = fit_scaled(X_train[:, cols], y_train)
        results[name] = {
            "scaler": scaler,
            "model": model,
            "train_loss": model.cost_history_[-1],
            "test_accuracy": model.score(scaler.transform(X_test[:, cols]), y_test),
        }
    two, full = results["two"], results["all"]
    print(
        f"Weights (standardized): {PAIR[0]} {two['model'].coef_[0]:.3f}, "
        f"{PAIR[1]} {two['model'].coef_[1]:.3f}, intercept {two['model'].intercept_:.3f}"
    )
    print(
        f"Test accuracy: two features {two['test_accuracy']:.4f}, "
        f"all 13 features {full['test_accuracy']:.4f}"
    )
    print(
        f"Training loss: two features {two['train_loss']:.4f}, "
        f"all 13 features {full['train_loss']:.4f}"
    )
    print("The other 11 columns (chest pain type, affected vessels and so on) carry extra")
    print("information. Patients who look alike in these two features but differ in the")
    print("others get similar probabilities here, so more of them land on the wrong side.")
    path = plot_boundary(X_test[:, pair], y_test, two["scaler"], two["model"])
    print(f"Figure saved to {path}")
    return results


if __name__ == "__main__":
    main()
