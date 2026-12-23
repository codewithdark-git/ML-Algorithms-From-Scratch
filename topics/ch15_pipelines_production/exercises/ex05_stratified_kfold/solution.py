"""Solution for Chapter 15, Exercise 5: Stratified K-Fold.

Plain k-fold shuffles all rows and cuts them into k pieces, so the share of patients
with disease differs from fold to fold. Stratified k-fold handles each class on its
own: shuffle the rows of one class and deal them into the folds like cards. Each fold
then holds the same number of rows of every class, give or take one.

The solution measures the difference on the 302 unique heart disease patients (46% with
disease) and on an imbalanced subset that keeps every healthy patient but only 12 sick
ones, where a plain fold sometimes contains no sick patient at all.

Run from the repository root::

    python topics/ch15_pipelines_production/exercises/ex05_stratified_kfold/solution.py
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    load_heart_disease,
)

Folds = Iterator[tuple[np.ndarray, np.ndarray]]


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_imbalanced(
    X: np.ndarray, y: np.ndarray, n_sick: int = 12, random_state: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Keep every healthy patient and ``n_sick`` randomly chosen sick ones."""
    rng = np.random.default_rng(random_state)
    sick = rng.choice(np.flatnonzero(y == 1), size=n_sick, replace=False)
    keep = np.sort(np.concatenate([np.flatnonzero(y == 0), sick]))
    return X[keep], y[keep]


def make_pipeline() -> Pipeline:
    """The chapter's pipeline: imputer -> scaler -> logistic regression."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)),
        ]
    )


def k_fold_indices(y: np.ndarray, k: int = 5, random_state: int = 42) -> Folds:
    """Plain k-fold: shuffle all rows, ignore the labels."""
    folds = np.array_split(np.random.default_rng(random_state).permutation(len(y)), k)
    for i in range(k):
        yield np.concatenate(folds[:i] + folds[i + 1 :]), folds[i]


def stratified_k_fold_indices(y: np.ndarray, k: int = 5, random_state: int = 42) -> Folds:
    """Yield ``(train_idx, test_idx)``; every fold keeps the class balance of ``y``.

    The cards are dealt in one long round: the second class starts at the fold after
    the one where the first class stopped. That also keeps the fold sizes within one row
    of each other. Starting every class at fold 0 would give the extra rows of every
    class to the same first folds.

    Raises
    ------
    ValueError
        If ``k`` < 2, or a class has fewer than ``k`` rows: then some fold could not
        contain that class.
    """
    y = np.asarray(y).ravel()
    if k < 2:
        raise ValueError(f"k must be at least 2, got {k}")
    classes, counts = np.unique(y, return_counts=True)
    if counts.min() < k:
        rare = classes[np.argmin(counts)]
        raise ValueError(f"class {rare} has only {counts.min()} rows, fewer than k={k}")

    rng = np.random.default_rng(random_state)
    dealt = np.concatenate([rng.permutation(np.flatnonzero(y == c)) for c in classes])
    fold_of = np.empty(len(y), dtype=int)
    fold_of[dealt] = np.arange(len(y)) % k  # 0, 1, ..., k-1, 0, 1, ...
    for i in range(k):
        yield np.flatnonzero(fold_of != i), np.flatnonzero(fold_of == i)


def cross_validate(
    make_model: Callable[[], Any], X: np.ndarray, y: np.ndarray, folds: Folds
) -> np.ndarray:
    """Accuracy per fold, with a new untrained model each time."""
    return np.array(
        [make_model().fit(X[tr], y[tr]).score(X[te], y[te]) for tr, te in folds], dtype=float
    )


def fold_shares(y: np.ndarray, folds: Folds) -> np.ndarray:
    """Share of sick patients (label 1) in each test fold."""
    return np.array([np.mean(y[test] == 1) for _, test in folds])


def balance_over_seeds(
    y: np.ndarray, k: int = 5, n_seeds: int = 200
) -> dict[str, dict[str, float]]:
    """How far the fold shares stray from the overall share, over many shuffles."""
    result = {}
    for name, splitter in (("plain", k_fold_indices), ("stratified", stratified_k_fold_indices)):
        shares = np.array([fold_shares(y, splitter(y, k, seed)) for seed in range(n_seeds)])
        result[name] = {
            "min_share": float(shares.min()),
            "max_share": float(shares.max()),
            "runs_with_empty_fold": float(np.mean((shares == 0).any(axis=1))),
        }
    return result


def main() -> None:
    print("Chapter 15, Exercise 5: stratified k-fold")
    X, y = load_heart_unique()
    _, y_rare = make_imbalanced(X, y)

    for title, labels in (("All 302 patients", y), ("Imbalanced subset", y_rare)):
        print(f"\n{title}: {np.sum(labels == 1)} of {len(labels)} sick ({labels.mean():.3f})")
        plain = fold_shares(labels, k_fold_indices(labels))
        stratified = fold_shares(labels, stratified_k_fold_indices(labels))
        print(f"  plain fold shares:      {plain.round(3)}")
        print(f"  stratified fold shares: {stratified.round(3)}")
        for name, stats in balance_over_seeds(labels).items():
            print(
                f"  200 shuffles, {name:<10}: share from {stats['min_share']:.3f} to "
                f"{stats['max_share']:.3f}; a fold with no sick patient in "
                f"{stats['runs_with_empty_fold']:.1%} of runs"
            )

    print("\nAccuracy of the chapter's pipeline (all patients, 5 folds):")
    for name, splitter in (("plain", k_fold_indices), ("stratified", stratified_k_fold_indices)):
        scores = cross_validate(make_pipeline, X, y, splitter(y))
        print(f"  {name:<10} {scores.round(3)}  mean {scores.mean():.4f} (+/- {scores.std():.4f})")
    print(
        "\nOn nearly balanced data the two means are close. With a rare class stratifying\n"
        "matters: you cannot measure recall on a fold that holds no sick patient."
    )


if __name__ == "__main__":
    main()
