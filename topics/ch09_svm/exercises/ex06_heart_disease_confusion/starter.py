"""
Starter for Exercise 6: Heart Disease Confusion Matrix
Chapter 9 - Support Vector Machines
Difficulty: Hard

Take the best RBF SVM from a grid search on the heart disease data, compute its
confusion matrix, precision, recall and F1, and compare them with logistic
regression. Which model wins on each metric? Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import KernelSVM, LogisticRegression
from ml_from_scratch.datasets import load_heart_disease

C_VALUES = (0.01, 0.1, 1.0, 10.0)
GAMMA_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)


def drop_duplicate_rows(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the first copy of every row, in file order (provided)."""
    _, first = np.unique(np.column_stack((X, y)), axis=0, return_index=True)
    first.sort()
    return X[first], y[first]


def standardize(X_train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Scale with the training mean and standard deviation only (provided)."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std == 0] = 1.0
    return [(X - mean) / std for X in (X_train, *others)]


def grid_search(folds) -> tuple[float, float, float]:
    """Best (C, gamma, score) over C_VALUES x GAMMA_VALUES.

    ``folds`` is a list of ``(X_fit, y_fit, X_score, y_score)`` tuples; the score
    of a pair is its mean accuracy over the folds. One fold is a hold-out search.
    """
    # TODO: KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation")
    raise NotImplementedError("TODO: implement grid_search")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return ``cm`` (rows = true), ``accuracy``, ``precision``, ``recall`` and ``f1``."""
    # TODO: count TN, FP, FN, TP; class 1 (disease) is the positive class.
    raise NotImplementedError("TODO: implement evaluate")


def main() -> None:
    X, y = load_heart_disease()  # y: 1 = disease
    print(f"Heart data: {len(X)} rows, {len(drop_duplicate_rows(X, y)[0])} of them unique")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    Z_train, Z_test = standardize(X_train, X_test)
    try:
        C, gamma, score = grid_search([(Z_train, y_train, Z_test, y_test)])
        print(f"Best C={C:g}, gamma={gamma:g}, accuracy {score:.4f}")
        svm = KernelSVM(C=C, gamma=gamma, selection="max_violation").fit(Z_train, y_train)
        logistic = LogisticRegression(learning_rate=0.1, n_iters=10_000, penalty=None)
        logistic.fit(Z_train, y_train)
        print("SVM:     ", evaluate(y_test, svm.predict(Z_test)))
        print("Logistic:", evaluate(y_test, logistic.predict(Z_test)))
        # TODO: repeat on drop_duplicate_rows(X, y), choosing C and gamma by
        # cross-validation on the training rows. Does the winner change?
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
