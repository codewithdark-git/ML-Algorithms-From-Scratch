"""Starter for Chapter 7, Exercise 6: Nonlinear Decision Boundary (Hard).

Show that logistic regression fails on two concentric rings, then add x1^2, x2^2 and
x1 x2 and show that it succeeds. Plot both boundaries.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex06_nonlinear_boundary/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LogisticRegression, StandardScaler, train_test_split

FIGURE_PATH = "figures/generated/nonlinear_decision_boundary.png"


def make_circles(
    n_samples: int = 400, noise: float = 0.1, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Class 1 on a ring of radius 0.5, class 0 on a ring of radius 1, noisy radii."""
    # TODO: rng = np.random.default_rng(seed); draw a noisy radius per class and a
    #       uniform angle, then return the points (radius * cos, radius * sin) and y.
    raise NotImplementedError("TODO: implement make_circles")


def add_quadratic_features(X: np.ndarray) -> np.ndarray:
    """Columns x1, x2, x1^2, x1 x2, x2^2."""
    # TODO: write it with np.column_stack, or use PolynomialFeatures(degree=2,
    #       include_bias=False) from ml_from_scratch.
    raise NotImplementedError("TODO: implement add_quadratic_features")


def fit_and_score(X_train, X_test, y_train, y_test) -> float:
    """Test accuracy of logistic regression on standardized features (provided)."""
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.5, n_iters=2000, penalty=None)
    model.fit(scaler.transform(X_train), y_train)
    return model.score(scaler.transform(X_test), y_test)


def main() -> None:
    print("Goal: poor accuracy on the raw features, above 0.95 with the squares")
    try:
        X, y = make_circles()
        split = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        print(f"Raw features: {fit_and_score(*split):.4f}")
        X_train, X_test, y_train, y_test = split
        accuracy = fit_and_score(
            add_quadratic_features(X_train), add_quadratic_features(X_test), y_train, y_test
        )
        print(f"With quadratic features: {accuracy:.4f}")
        # TODO: predict on a np.meshgrid, draw both 0.5 contours, save to FIGURE_PATH.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
