"""Solution for Chapter 15, Exercise 4: Pipeline-Aware Cross-Validation.

Change ``k_fold_cross_validation`` so it accepts a ``Pipeline`` object you have
already built, and give every fold a fresh copy made with ``copy.deepcopy``.

Why the copy matters: ``fit`` mutates the object it is called on. If the same
object is reused, (1) the caller's pipeline is left fitted on whatever the last
fold saw, and (2) any step that keeps state between calls to ``fit`` (a scaler
that updates running statistics, a model that warm-starts from its previous
weights) carries what it learned in earlier folds into later ones. Earlier
folds' training rows include the later folds' test rows, so the later scores
are no longer measured on unseen data. ``IncrementalScaler`` below is such a
step, and ``fold_scaler_means`` shows the leak directly.

On the chapter's heart data the new function gives the chapter's five scores, because
a deep copy of an untrained pipeline is the same thing as a newly built one.

Run from the repository root::

    python topics/ch15_pipelines_production/exercises/ex04_pipeline_aware_cv/solution.py
"""

from __future__ import annotations

import copy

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
    X = np.asarray(X)
    y = np.asarray(y)
    scores, fitted = [], []
    for train_idx, test_idx in k_fold_indices(len(y), k, random_state):
        model = copy.deepcopy(pipeline) if copy_per_fold else pipeline
        model.fit(X[train_idx], y[train_idx])
        scores.append(float(model.score(X[test_idx], y[test_idx])))
        fitted.append(model)
    scores_arr = np.array(scores)
    return (scores_arr, fitted) if return_pipelines else scores_arr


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
    """The chapter's 242 training patients: unique rows, 1 = disease, split with seed 42."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    X_train, _, y_train, _ = train_test_split(X[keep], y[keep], test_size=0.2, random_state=42)
    return X_train, y_train


def chapter_pipeline() -> Pipeline:
    """The chapter's ``make_pipeline``: imputer -> scaler -> unpenalized logistic regression."""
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
    X_imp = SimpleImputer(strategy="mean").fit_transform(X)
    pipe = Pipeline([("scaler", IncrementalScaler()), ("model", LogisticRegression(n_iters=20))])
    out = []
    folds = list(k_fold_indices(len(y), k, random_state))
    for train_idx, _ in folds:
        model = copy.deepcopy(pipe) if copy_per_fold else pipe
        model.fit(X_imp[train_idx], y[train_idx])
        out.append(
            {
                "learned_mean": model.named_steps["scaler"].mean_.copy(),
                "train_mean": X_imp[train_idx].mean(axis=0),
                "n_seen": model.named_steps["scaler"].n_seen_,
            }
        )
    return out


def main() -> None:
    print("Chapter 15, Exercise 4: pipeline-aware cross-validation")
    X_heart, y_heart = load_heart_train()
    pipeline = chapter_pipeline()

    scores = k_fold_cross_validation(pipeline, X_heart, y_heart, k=5)
    print(f"Heart data, {len(y_heart)} training patients, fresh deepcopy per fold:")
    print(f"Fold accuracies: {np.round(scores, 3)}")
    print(f"Mean accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    print(f"Caller's pipeline still unfitted: {pipeline.named_steps['scaler'].mean_ is None}")

    X, y = make_data()
    print("\nA stateful step (on synthetic data) shows what reuse carries between folds:")
    for label, flag in [("deepcopy per fold", True), ("one reused object", False)]:
        rows = fold_scaler_means(X, y, copy_per_fold=flag)
        gaps = [np.abs(r["learned_mean"] - r["train_mean"]).max() for r in rows]
        seen = [r["n_seen"] for r in rows]
        print(f"  {label:<18} rows seen by scaler: {seen}  max |mean gap|: {max(gaps):.4f}")
    print(
        "With reuse, fold 2's scaler has already seen fold 1's training rows, which\n"
        "include fold 2's test rows, so later folds are scored on data that shaped\n"
        "their preprocessing."
    )


if __name__ == "__main__":
    main()
