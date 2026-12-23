"""Starter for Chapter 5, Exercise 5: Feature Comparison on Heart Data.

Predict cholesterol from age, then add resting blood pressure, then maximum
heart rate, and see whether each extra feature helps. Loading is provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 5 --variant starter
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, load_heart_disease, r2_score  # noqa: F401
from ml_from_scratch.datasets import HEART_FEATURES

FEATURE_SETS = (("age",), ("age", "trestbps"), ("age", "trestbps", "thalach"))


def load_table() -> np.ndarray:
    """The 13 feature columns of data/raw/heart.csv, in the order of ``HEART_FEATURES``."""
    X, _ = load_heart_disease()  # the disease label is not used in this exercise
    return X


def unique_patients() -> np.ndarray:
    """The 302 distinct rows (compared on every column, including the label)."""
    X, disease = load_heart_disease()
    return np.unique(np.column_stack((X, disease)), axis=0)[:, : X.shape[1]]


def select(table: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Pick columns by name."""
    return table[:, [HEART_FEATURES.index(name) for name in names]]


def training_fit(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return training R^2 and the coefficients on standardized features."""
    # TODO 1. Standardize X, fit LinearRegression, and return (training R^2, coefficients).
    raise NotImplementedError("TODO 1: write training_fit")


def cross_validated_r2(
    X: np.ndarray, y: np.ndarray, n_folds: int = 5, n_repeats: int = 20, random_state: int = 0
) -> float:
    """R^2 of held-out predictions, averaged over ``n_repeats`` random fold assignments."""
    # TODO 2. For each repeat, assign every patient to one of n_folds folds, predict each fold
    #         with a model fitted on the others, and score all held-out predictions with r2_score.
    #         Return the mean score.
    raise NotImplementedError("TODO 2: write cross_validated_r2")


def main() -> None:
    table, patients = load_table(), unique_patients()
    chol, chol_unique = select(table, ("chol",)).ravel(), select(patients, ("chol",)).ravel()
    print(f"{len(table)} rows, {len(patients)} unique patients, target: cholesterol")
    for names in FEATURE_SETS:
        r2, _ = training_fit(select(table, names), chol)
        cv_r2 = cross_validated_r2(select(patients, names), chol_unique)
        print(f"{', '.join(names)}: train R^2 {r2:.4f}, cross-validated R^2 {cv_r2:.4f}")
    # TODO 3: does adding a feature always improve performance? Compare the two numbers.


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
