"""Starter for Chapter 7, Exercise 2: Training Without Scaling (Easy).

Train logistic regression on raw and on standardized heart disease features. Compare the
iterations needed to converge, the test accuracy and the coefficient sizes.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex02_training_without_scaling/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import load_heart_disease


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease (provided)."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def largest_safe_step(X: np.ndarray) -> float:
    """2 / L, with L the largest eigenvalue of X^T X / (4m), intercept column included."""
    # TODO: add a column of ones, then use np.linalg.eigvalsh.
    raise NotImplementedError("TODO: implement largest_safe_step")


def iterations_to_converge(cost_history, optimum: float, tol: float = 0.01) -> int | None:
    """First iteration (1-based) with a loss within ``tol`` of ``optimum``, else None."""
    # TODO: compare every entry of cost_history with optimum + tol.
    raise NotImplementedError("TODO: implement iterations_to_converge")


def compare_scaling(X_train, X_test, y_train, y_test, n_iters: int = 5000) -> dict:
    """Train both models with the same iteration budget and collect the three comparisons."""
    # TODO: standardize a copy of the data with StandardScaler (fit on the training rows).
    # TODO: fit LogisticRegression(penalty=None) on both versions, each with 2/3 of its
    #       own largest_safe_step as learning rate.
    # TODO: use the lowest loss of the scaled run as the optimum for both runs. Why is
    #       that allowed when there is no penalty?
    # TODO: divide the scaled coefficients by scaler.scale_ before comparing sizes.
    raise NotImplementedError("TODO: implement compare_scaling")


def main() -> None:
    split = load_heart_split()
    print("Column ranges of the raw training data:", np.ptp(split[0], axis=0).round(1))
    try:
        print(f"Largest safe learning rate, raw features: {largest_safe_step(split[0]):.2g}")
        print(compare_scaling(*split))
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
