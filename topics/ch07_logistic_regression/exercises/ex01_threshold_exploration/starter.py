"""Starter for Chapter 7, Exercise 1: Threshold Exploration (Easy).

Train logistic regression on the heart disease data, then compute precision, recall and
F1 for the thresholds 0.3, 0.5 and 0.7. The data split is provided.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex01_threshold_exploration/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import load_heart_disease

THRESHOLDS = (0.3, 0.5, 0.7)


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease (provided)."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def disease_probabilities(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, n_iters: int = 3000
) -> np.ndarray:
    """P(disease) for every test row."""
    # TODO: standardize with StandardScaler, fitted on the training rows only.
    # TODO: fit LogisticRegression(learning_rate=0.5, n_iters=n_iters, penalty=None).
    # TODO: return column 1 of predict_proba.
    raise NotImplementedError("TODO: implement disease_probabilities")


def threshold_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """Dict with threshold, tp, fp, fn, tn, precision, recall and f1."""
    # TODO: label a row positive when proba >= threshold, then count the four cells.
    # TODO: return 0.0 for a ratio whose denominator is zero.
    raise NotImplementedError("TODO: implement threshold_metrics")


def main() -> None:
    X_train, X_test, y_train, y_test = load_heart_split()
    print(f"{len(y_train)} training rows, {len(y_test)} test rows, {y_test.sum()} with disease")
    try:
        proba = disease_probabilities(X_train, X_test, y_train)
        for t in THRESHOLDS:
            print(threshold_metrics(y_test, proba, t))
        # TODO: which threshold would you use for clinical screening, and why?
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
