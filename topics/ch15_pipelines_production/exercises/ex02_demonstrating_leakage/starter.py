"""Starter for Chapter 15, Exercise 2: Demonstrating Leakage.

Fit the ``StandardScaler`` on the full dataset before splitting (the bug), and compare
the test accuracy with the correct order over 20 splits. The model is an RBF
``KernelSVM`` on the 302 unique heart disease patients.

Before you run anything, write your guess in ``EXPECTED_DIFFERENCE``. Then fill in the
TODOs and run::

    python scripts/run_exercise.py --chapter 15 --exercise 2 --variant starter
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import (  # noqa: F401 - used once the TODOs are filled in
    KernelSVM,
    Pipeline,
    StandardScaler,
    load_heart_disease,
    train_test_split,
)

# TODO: how far do you expect the average accuracy to move (leaky - correct)? e.g. 0.02
EXPECTED_DIFFERENCE: float | None = None


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_model() -> KernelSVM:
    """The SVM named in the exercise. Provided."""
    return KernelSVM(kernel="rbf", C=1.0, gamma=0.1, random_state=42)


def correct_accuracy(
    X: np.ndarray, y: np.ndarray, seed: int, test_size: float = 0.2
) -> tuple[float, StandardScaler]:
    """Split first, then fit a scaler -> model Pipeline on the training rows.

    Return (test accuracy, the fitted scaler).
    """
    # TODO: train_test_split(..., random_state=seed), build the Pipeline, fit, score.
    raise NotImplementedError("TODO: implement correct_accuracy")


def leaky_accuracy(
    X: np.ndarray, y: np.ndarray, seed: int, test_size: float = 0.2
) -> tuple[float, StandardScaler]:
    """The bug: fit the scaler on ALL rows, transform, then split the scaled data.

    Use the same ``seed`` and ``test_size``, so the same patients are tested.
    Return (test accuracy, the fitted scaler).
    """
    # TODO: StandardScaler().fit(X) on every row, split the transformed data, fit the model.
    raise NotImplementedError("TODO: implement leaky_accuracy")


def compare_over_splits(X: np.ndarray, y: np.ndarray, n_splits: int = 20) -> dict[str, np.ndarray]:
    """Run both procedures for seeds 0 .. n_splits - 1.

    Return arrays under the keys 'correct', 'leaky' and 'difference' (leaky - correct).
    """
    # TODO: loop over the seeds and collect both accuracies.
    raise NotImplementedError("TODO: implement compare_over_splits")


def main() -> None:
    print("Chapter 15, Exercise 2 (starter): demonstrating leakage")
    X, y = load_heart_unique()
    print(f"{len(y)} unique patients, {y.sum()} with disease")
    print(f"Your expected difference: {EXPECTED_DIFFERENCE}")
    try:
        print(f"seed 0, correct: {correct_accuracy(X, y, seed=0)[0]:.4f}")
        print(f"seed 0, leaky:   {leaky_accuracy(X, y, seed=0)[0]:.4f}")
        res = compare_over_splits(X, y)
        print(f"mean leaky - correct: {res['difference'].mean():+.4f}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
