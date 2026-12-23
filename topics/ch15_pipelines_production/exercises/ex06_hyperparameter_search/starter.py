"""Starter for Chapter 15, Exercise 6: Hyperparameter Search.

Write ``grid_search``: score every combination of learning rate and regularization
strength with cross-validation on the training rows, refit the best one, then report one
test score. The data, the pipeline and k-fold cross-validation are provided. Fill in the
TODOs, then run::

    python scripts/run_exercise.py --chapter 15 --exercise 6 --variant starter
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product  # noqa: F401 - used in TODO 1
from typing import Any

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    load_heart_disease,
    train_test_split,
)

# A small C is a strong L2 penalty.
PARAM_GRID = {"learning_rate": [0.001, 0.01, 0.1, 0.5], "C": [0.001, 0.01, 0.1, 1.0, 100.0]}


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_pipeline(learning_rate: float = 0.1, C: float = 1.0, n_iters: int = 500) -> Pipeline:
    """imputer -> scaler -> L2-regularized logistic regression. Provided."""
    model = LogisticRegression(learning_rate=learning_rate, C=C, n_iters=n_iters, penalty="l2")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def k_fold_cross_validation(
    make_model: Callable[[], Any], X: np.ndarray, y: np.ndarray, k: int = 5, random_state: int = 42
) -> np.ndarray:
    """The chapter's k-fold cross-validation. Provided."""
    folds = np.array_split(np.random.default_rng(random_state).permutation(len(y)), k)
    scores = []
    for i, test in enumerate(folds):
        train = np.concatenate(folds[:i] + folds[i + 1 :])
        scores.append(make_model().fit(X[train], y[train]).score(X[test], y[test]))
    return np.array(scores)


@dataclass
class SearchResult:
    """What ``grid_search`` returns. ``table`` has one dict (params, mean, std) per combination."""

    best_params: dict[str, Any]
    best_cv_score: float
    best_model: Any
    table: list[dict[str, Any]] = field(default_factory=list)


def grid_search(
    make_model: Callable[..., Any],
    param_grid: Mapping[str, Sequence[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int = 5,
    random_state: int = 42,
) -> SearchResult:
    """Score every combination on the training rows and refit the best one."""
    # TODO 1: loop over every combination (itertools.product) and build a params dict.
    # TODO 2: score it with k_fold_cross_validation, always with the same random_state.
    # TODO 3: pick the best mean, refit make_model(**best) on all training rows.
    raise NotImplementedError("TODO: implement grid_search")


def main() -> None:
    print("Chapter 15, Exercise 6 (starter): hyperparameter search")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"{len(y_train)} training patients, {len(y_test)} test patients")
    try:
        result = grid_search(make_pipeline, PARAM_GRID, X_train, y_train)
        print(f"Best: {result.best_params}, CV accuracy {result.best_cv_score:.4f}")
        # TODO 4: print the test accuracy of result.best_model, once.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
