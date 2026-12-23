"""Starter for Chapter 15, Exercise 5: Stratified K-Fold.

Write ``stratified_k_fold_indices`` so that every fold keeps roughly the class balance
of the full dataset, and compare it with plain k-fold on the 302 unique heart disease
patients. The data, plain k-fold and the balance report are provided. Fill in the TODOs,
then run::

    python scripts/run_exercise.py --chapter 15 --exercise 5 --variant starter
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from ml_from_scratch import load_heart_disease

Folds = Iterator[tuple[np.ndarray, np.ndarray]]


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def k_fold_indices(y: np.ndarray, k: int = 5, random_state: int = 42) -> Folds:
    """Plain k-fold: shuffle all rows, ignore the labels. Provided."""
    folds = np.array_split(np.random.default_rng(random_state).permutation(len(y)), k)
    for i in range(k):
        yield np.concatenate(folds[:i] + folds[i + 1 :]), folds[i]


def stratified_k_fold_indices(y: np.ndarray, k: int = 5, random_state: int = 42) -> Folds:
    """Yield ``(train_idx, test_idx)``; every fold keeps the class balance of ``y``.

    Raise ValueError if ``k`` < 2 or if a class has fewer than ``k`` rows.
    """
    # TODO 1: check k and the class counts (np.unique with return_counts=True).
    # TODO 2: for each class, find its row numbers and shuffle them.
    # TODO 3: deal the rows into the k folds like cards.
    # TODO 4: yield (all other rows, the rows of this fold) for each fold.
    raise NotImplementedError("TODO: implement stratified_k_fold_indices")


def fold_shares(y: np.ndarray, folds: Folds) -> np.ndarray:
    """Share of sick patients (label 1) in each test fold. Provided."""
    return np.array([np.mean(y[test] == 1) for _, test in folds])


def main() -> None:
    print("Chapter 15, Exercise 5 (starter): stratified k-fold")
    _, y = load_heart_unique()
    print(f"Share with disease overall: {y.mean():.3f}")
    print(f"Plain fold shares:          {fold_shares(y, k_fold_indices(y)).round(3)}")
    try:
        print(
            f"Stratified fold shares:     {fold_shares(y, stratified_k_fold_indices(y)).round(3)}"
        )
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")
    # TODO 5: repeat with a rare class (keep only 12 sick patients). How often does a
    # plain fold contain no sick patient? Then cross-validate a pipeline with both.


if __name__ == "__main__":
    main()
