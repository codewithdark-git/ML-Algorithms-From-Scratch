"""Starter for Chapter 15, Exercise 4: Pipeline-Aware Cross-Validation.

Change ``k_fold_cross_validation`` so it accepts a ``Pipeline`` object you have
already built and fits a fresh ``copy.deepcopy`` of it in every fold. Then use the
provided ``IncrementalScaler`` (a step whose ``fit`` accumulates statistics) to
show what reusing one object across folds carries from earlier folds into later
ones. Fold indices, the scaler, the pipeline builder and the data are provided.
Fill in the TODOs, then run::

    python scripts/run_exercise.py --chapter 15 --exercise 4 --variant starter
"""

from __future__ import annotations

import copy  # noqa: F401 - used once the TODOs are filled in

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    load_heart_disease,
    train_test_split,
)


def k_fold_indices(n_samples: int, k: int = 5, random_state: int = 42):
    """Yield (train_idx, test_idx) for k nearly equal folds of a shuffled range.

    Same fold-size rule as the chapter (the first ``n_samples % k`` folds get
    one extra row), with ``np.random.default_rng`` for the shuffle.
    """
    if not 2 <= k <= n_samples:
        raise ValueError(f"k must be between 2 and n_samples={n_samples}, got {k}")
    shuffled = np.random.default_rng(random_state).permutation(n_samples)
    fold_sizes = np.full(k, n_samples // k)
    fold_sizes[: n_samples % k] += 1
    pos = 0
    for size in fold_sizes:
        test_idx = shuffled[pos : pos + size]
        train_idx = np.concatenate([shuffled[:pos], shuffled[pos + size :]])
        yield train_idx, test_idx
        pos += size


def k_fold_cross_validation(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    random_state: int = 42,
    copy_per_fold: bool = True,
    return_pipelines: bool = False,
):
    """Cross-validate an already-built pipeline.

    Each fold fits ``copy.deepcopy(pipeline)``, so the caller's object is never
    touched and no state flows between folds. ``copy_per_fold=False`` reuses the
    one object instead; it exists only to demonstrate the bug.

    Returns the array of fold scores, plus the list of fitted fold pipelines if
    ``return_pipelines`` is true.
    """
    # TODO: loop over k_fold_indices; give each fold copy.deepcopy(pipeline)
    #       (or the same object when copy_per_fold is False), fit on the train rows,
    #       score on the test rows, and collect the scores (and fitted pipelines).
    raise NotImplementedError("TODO: implement k_fold_cross_validation")


class IncrementalScaler:
    """Standardizer whose ``fit`` *updates* running statistics, like ``partial_fit``.

    Fitting it twice on different batches gives the statistics of both batches
    together. That is reasonable for streaming data, and it is exactly the kind
    of step that leaks when one object is reused across folds.
    """

    def __init__(self):
        self.n_seen_ = 0
        self.mean_: np.ndarray | None = None
        self._m2: np.ndarray | None = None

    def fit(self, X: np.ndarray, y=None) -> IncrementalScaler:
        X = np.asarray(X, dtype=float)
        n_b = X.shape[0]
        mean_b = X.mean(axis=0)
        m2_b = ((X - mean_b) ** 2).sum(axis=0)
        if self.n_seen_ == 0:
            self.mean_, self._m2 = mean_b, m2_b
        else:  # Chan et al. parallel update of mean and sum of squares
            n_a = self.n_seen_
            delta = mean_b - self.mean_
            n = n_a + n_b
            self.mean_ = self.mean_ + delta * n_b / n
            self._m2 = self._m2 + m2_b + delta**2 * n_a * n_b / n
        self.n_seen_ += n_b
        return self

    @property
    def scale_(self) -> np.ndarray:
        std = np.sqrt(self._m2 / self.n_seen_)
        return np.where(std == 0, 1.0, std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise ValueError("IncrementalScaler is not fitted")
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X).transform(X)


def make_pipeline(scaler=None, n_iters: int = 300) -> Pipeline:
    """imputer -> scaler -> logistic regression (the chapter's pipeline)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", scaler if scaler is not None else StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.5, n_iters=n_iters)),
        ]
    )


def load_heart_train() -> tuple[np.ndarray, np.ndarray]:
    """The chapter's 242 training patients: unique rows, 1 = disease, split with seed 42. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    X_train, _, y_train, _ = train_test_split(X[keep], y[keep], test_size=0.2, random_state=42)
    return X_train, y_train


def chapter_pipeline() -> Pipeline:
    """The chapter's ``make_pipeline``: imputer -> scaler -> unpenalized logistic regression. Provided."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)),
        ]
    )


def make_data(
    n_samples: int = 300, missing_rate: float = 0.1, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Binary problem with offset features and some missing values."""
    rng = np.random.default_rng(random_state)
    Z = rng.normal(size=(n_samples, 6))
    X = Z * np.array([1, 10, 0.5, 3, 1, 2]) + np.array([0, 50, -3, 10, 0, 5])
    y = (Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 2] + 0.5 * rng.normal(size=n_samples) > 0).astype(int)
    X[rng.random(X.shape) < missing_rate] = np.nan
    return X, y


def fold_scaler_means(
    X: np.ndarray, y: np.ndarray, k: int = 5, random_state: int = 42, copy_per_fold: bool = True
) -> list[dict[str, np.ndarray]]:
    """For each fold: the scaler's learned mean vs the mean of that fold's training rows.

    Uses ``IncrementalScaler`` on imputed data so the two can be compared exactly.
    """
    # TODO: impute X once, then for each fold fit a (copied or reused) scaler ->
    #       model pipeline and record the scaler's mean_, the train rows' mean and n_seen_.
    raise NotImplementedError("TODO: implement fold_scaler_means")


def main() -> None:
    print("Chapter 15, Exercise 4 (starter): pipeline-aware cross-validation")
    X_heart, y_heart = load_heart_train()
    X, y = make_data()
    try:
        scores = k_fold_cross_validation(chapter_pipeline(), X_heart, y_heart, k=5)
        print(f"Fold accuracies on the heart data: {np.round(scores, 3)}")
        print("The chapter printed:               [0.857 0.816 0.771 0.833 0.708]")
        for flag in (True, False):
            rows = fold_scaler_means(X, y, copy_per_fold=flag)
            print(f"copy_per_fold={flag}: rows seen {[r['n_seen'] for r in rows]}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
