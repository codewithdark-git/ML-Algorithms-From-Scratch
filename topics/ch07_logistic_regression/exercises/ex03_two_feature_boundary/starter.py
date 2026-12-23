"""Starter for Chapter 7, Exercise 3: Two-Feature Decision Boundary (Medium).

Train logistic regression on two heart disease features, plot the patients and the
decision boundary, and compare the accuracy with the full 13-feature model.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex03_two_feature_boundary/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES

PAIR = ("thalach", "oldpeak")  # any two names from HEART_FEATURES
FIGURE_PATH = "figures/generated/two_feature_decision_boundary.png"


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease (provided)."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def fit_scaled(X_train: np.ndarray, y_train: np.ndarray, n_iters: int = 2000):
    """Return (scaler, model), both fitted on the training rows."""
    # TODO: StandardScaler, then LogisticRegression(learning_rate=0.5, penalty=None).
    raise NotImplementedError("TODO: implement fit_scaled")


def boundary_line(scaler, model, x1: np.ndarray) -> np.ndarray:
    """Second feature (raw units) on the P = 0.5 line for given first-feature values."""
    # TODO: standardize x1, solve b + w1*z1 + w2*z2 = 0 for z2, convert z2 back.
    raise NotImplementedError("TODO: implement boundary_line")


def plot_boundary(X, y, scaler, model, path: str = FIGURE_PATH) -> str:
    """Scatter plot with shaded probabilities and the boundary; returns the path."""
    # TODO: predict_proba on a np.meshgrid, contourf, the line, one scatter per class.
    raise NotImplementedError("TODO: implement plot_boundary")


def main() -> None:
    X_train, X_test, y_train, y_test = load_heart_split()
    columns = [HEART_FEATURES.index(name) for name in PAIR]
    print(f"Using columns {columns} ({', '.join(PAIR)}) of {X_train.shape[1]}")
    try:
        scaler, model = fit_scaled(X_train[:, columns], y_train)
        print(f"Test accuracy: {model.score(scaler.transform(X_test[:, columns]), y_test):.4f}")
        # TODO: fit the same model on all 13 features and explain the gap.
        print(plot_boundary(X_test[:, columns], y_test, scaler, model))
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
