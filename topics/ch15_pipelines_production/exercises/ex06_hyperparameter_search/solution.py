"""Solution for Chapter 15, Exercise 6: Hyperparameter Search.

Try every combination of learning rate and regularization strength for logistic
regression. Each combination is scored by cross-validation on the training rows only.
The best one is refitted on all training rows, and the test set is used once, at the
end, for a combination that is already fixed.

The model is a whole pipeline, so every fold also refits the imputer and the scaler.
All combinations are scored on the same folds. Otherwise part of the difference
between two combinations would come from the folds and not from the settings.

``C`` is the inverse regularization strength: a small ``C`` is a strong L2 penalty.

Run from the repository root::

    python topics/ch15_pipelines_production/exercises/ex06_hyperparameter_search/solution.py
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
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

PARAM_GRID = {"learning_rate": [0.001, 0.01, 0.1, 0.5], "C": [0.001, 0.01, 0.1, 1.0, 100.0]}


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_pipeline(learning_rate: float = 0.1, C: float = 1.0, n_iters: int = 500) -> Pipeline:
    """imputer -> scaler -> L2-regularized logistic regression."""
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
    """The chapter's k-fold cross-validation: a new model per fold, one score per fold."""
    folds = np.array_split(np.random.default_rng(random_state).permutation(len(y)), k)
    scores = []
    for i, test in enumerate(folds):
        train = np.concatenate(folds[:i] + folds[i + 1 :])
        scores.append(make_model().fit(X[train], y[train]).score(X[test], y[test]))
    return np.array(scores)


@dataclass
class SearchResult:
    """Everything the search learned from the training rows, and the refitted model."""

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
    """Score every combination in ``param_grid`` and refit the best one.

    The function has no argument for test data, so it cannot use any by mistake.
    On a tie the combination that comes first in the grid wins.
    """
    if not param_grid or any(len(values) == 0 for values in param_grid.values()):
        raise ValueError("param_grid needs at least one value for every parameter")
    table = []
    for values in product(*param_grid.values()):
        params = dict(zip(param_grid, values))
        scores = k_fold_cross_validation(
            lambda params=params: make_model(**params), X_train, y_train, k, random_state
        )
        table.append({"params": params, "mean": float(scores.mean()), "std": float(scores.std())})
    best = max(table, key=lambda row: row["mean"])  # max keeps the first of equal rows
    model = make_model(**best["params"]).fit(X_train, y_train)
    return SearchResult(best["params"], best["mean"], model, table)


def main() -> None:
    print("Chapter 15, Exercise 6: hyperparameter search")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(
        f"{len(y_train)} training patients, {len(y_test)} test patients (untouched until the end)"
    )

    result = grid_search(make_pipeline, PARAM_GRID, X_train, y_train)

    print("\nMean 5-fold accuracy on the training rows:")
    print("learning_rate" + "".join(f"  C={C:<7}" for C in PARAM_GRID["C"]))
    means = {tuple(row["params"].values()): row["mean"] for row in result.table}
    for lr in PARAM_GRID["learning_rate"]:
        print(f"{lr:<13}" + "".join(f"  {means[lr, C]:<9.4f}" for C in PARAM_GRID["C"]))

    n_best = sum(bool(np.isclose(row["mean"], result.best_cv_score)) for row in result.table)
    best_row = next(row for row in result.table if row["params"] == result.best_params)
    print(f"\nBest combination: {result.best_params} ({n_best} combination(s) share this score)")
    print(f"  cross-validation accuracy: {result.best_cv_score:.4f} (+/- {best_row['std']:.4f})")
    # The only line that uses the test set. Nothing is chosen after it.
    print(f"  final test accuracy:       {result.best_model.score(X_test, y_test):.4f}")
    print(
        "\nThe score below 0.5 is a diverging run, not a bad model: with C=0.001 the penalty\n"
        "alone multiplies the weights by about -1.6 in every step at learning rate 0.5, so\n"
        "they grow without limit. The two settings have to be searched together.\n"
        "\nMost gaps between settings are smaller than the spread between folds, so do not read\n"
        "much into the winner. Its cross-validation score tends to be a little too high, because\n"
        "you picked it for being the highest of many. The test score has no such bias, but it\n"
        "rests on 60 patients, so one patient moves it by almost 0.02."
    )


if __name__ == "__main__":
    main()
