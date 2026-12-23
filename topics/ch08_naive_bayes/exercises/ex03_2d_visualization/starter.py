"""Starter for Chapter 8, Exercise 3: 2D Visualization (Medium).

Train Naive Bayes on two heart disease features, plot the patients, the probability heatmap
and the boundary, and compare the shape with logistic regression.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex03_2d_visualization/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB, load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES

PAIR = ("thalach", "oldpeak")  # any two names from HEART_FEATURES
FIGURE_PATH = "figures/generated/naive_bayes_2d_boundary.png"


def load_two_feature_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's split (labels 1 = disease), reduced to ``PAIR`` (provided)."""
    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cols = [HEART_FEATURES.index(name) for name in PAIR]
    return X_train[:, cols], X_test[:, cols], y_train, y_test


def quadratic_coefficients(model: GaussianNB) -> np.ndarray:
    """Coefficient of ``x_i^2`` in ``log P(1 | x) - log P(0 | x)`` for each feature."""
    # TODO: write the log-odds with the Gaussian formula and collect the x_i^2 terms.
    #       model.var_ has one row per class.
    raise NotImplementedError("TODO: implement quadratic_coefficients")


def plot_models(models: dict, X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH) -> str:
    """One panel per model: heatmap, contour lines, 0.5 boundary and patients."""
    # TODO: predict_proba on a np.meshgrid; pcolormesh for the heatmap; contour for the
    #       lines; a thick contour at 0.5 for the boundary; one scatter per class.
    raise NotImplementedError("TODO: implement plot_models")


def main() -> None:
    X_train, X_test, y_train, y_test = load_two_feature_split()
    nb = GaussianNB().fit(X_train, y_train)
    print(f"Naive Bayes on {' and '.join(PAIR)}: test accuracy {nb.score(X_test, y_test):.4f}")
    # TODO: fit LogisticRegression on the same two features (standardize them first).
    try:
        print(f"x^2 coefficients of the log-odds: {quadratic_coefficients(nb)}")
        print(plot_models({"Naive Bayes": nb}, X_test, y_test))
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
