"""Solution for Chapter 15, Exercise 7: Production Pipeline (repository extra).

``ProductionPipeline`` joins the pieces of the chapter behind one object:

- ``fit`` cross-validates on the training rows, then fits imputer, scaler and model on
  all of them and notes how the model was made (rows, features, settings, score, date);
- ``evaluate`` returns accuracy, precision, recall, F1 and the confusion matrix;
- ``predict`` checks its input first, so a table with a missing or extra column gives a
  clear error and not a wrong prediction;
- ``save`` and ``load`` keep the fitted pipeline and those notes in one file.

It runs on the 302 unique heart disease patients. A few cholesterol readings of the test
rows are blanked out at the end, to show that a gap is filled with a value learned from
the training rows.

Run from the repository root (writes ``build/ch15_ex07/heart_pipeline.pkl``)::

    python topics/ch15_pipelines_production/exercises/ex07_production_pipeline/solution.py
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    ModelSerializer,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    StratifiedKFold,
    accuracy_score,
    clone,
    confusion_matrix,
    cross_val_score,
    f1_score,
    load_heart_disease,
    precision_score,
    recall_score,
    train_test_split,
)
from ml_from_scratch.datasets import HEART_FEATURES

OUTPUT_DIR = Path("build") / "ch15_ex07"


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


class ProductionPipeline:
    """Imputer, scaler and classifier with validation, metrics, notes and storage.

    Parameters
    ----------
    model : estimator, optional
        Any classifier of the package; logistic regression by default. The object
        itself is never fitted, only copies of it.
    imputer_strategy : {'mean', 'median', 'most_frequent'}
        How gaps are filled.
    cv_folds : int
        Number of stratified folds.
    random_state : int
        Seed for the folds.
    """

    def __init__(
        self,
        model: Any = None,
        imputer_strategy: str = "mean",
        cv_folds: int = 5,
        random_state: int = 42,
    ):
        self.model = model
        self.imputer_strategy = imputer_strategy
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.pipeline_: Pipeline | None = None
        self.metadata_: dict[str, Any] = {}

    def _build(self) -> Pipeline:
        model = self.model
        if model is None:
            model = LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy=self.imputer_strategy)),
                ("scaler", StandardScaler()),
                ("model", clone(model)),
            ]
        )

    def fit(
        self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str] | None = None
    ) -> ProductionPipeline:
        """Cross-validate, then fit on all given rows. Pass training rows only."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        names = list(feature_names or [f"x{j}" for j in range(X.shape[1])])
        if len(names) != X.shape[1]:
            raise ValueError(f"{len(names)} feature names for {X.shape[1]} columns")
        folds = StratifiedKFold(self.cv_folds, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(self._build(), X, y, cv=folds)
        self.pipeline_ = self._build().fit(X, y)
        classes, counts = np.unique(y, return_counts=True)
        self.metadata_ = {
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": repr(self.pipeline_.named_steps["model"]),
            "imputer_strategy": self.imputer_strategy,
            "n_rows": len(y),
            "class_counts": dict(zip(classes.tolist(), counts.tolist())),
            "feature_names": names,
            "cv_accuracy_mean": float(scores.mean()),
            "cv_accuracy_std": float(scores.std()),
        }
        return self

    def _checked(self, X: np.ndarray) -> np.ndarray:
        """Return X as a float table, or raise an error that says what is wrong."""
        if self.pipeline_ is None:
            raise RuntimeError("ProductionPipeline is not fitted; call fit() or load() first")
        X = np.asarray(X, dtype=float)
        names = self.metadata_["feature_names"]
        if X.ndim != 2 or X.shape[1] != len(names):
            raise ValueError(
                f"expected a table with the {len(names)} columns {names}, got {X.shape}"
            )
        if np.isinf(X).any():
            raise ValueError("the input contains infinite values")
        return X

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Labels for raw rows; NaN marks a missing value."""
        X = self._checked(X)
        assert self.pipeline_ is not None
        return self.pipeline_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities for raw rows, if the model supports them."""
        X = self._checked(X)
        assert self.pipeline_ is not None
        return self.pipeline_.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Test metrics; the positive class is 1 (disease)."""
        predicted = self.predict(X)
        return {
            "accuracy": accuracy_score(y, predicted),
            "precision": precision_score(y, predicted),
            "recall": recall_score(y, predicted),
            "f1": f1_score(y, predicted),
            "confusion_matrix": confusion_matrix(y, predicted).tolist(),
        }

    def save(self, path: str | Path) -> Path:
        """Write the fitted pipeline and its metadata to one file."""
        if self.pipeline_ is None:
            raise RuntimeError("ProductionPipeline is not fitted; there is nothing to save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ModelSerializer.save(self.pipeline_, path, metadata=self.metadata_)
        return path

    @classmethod
    def load(cls, path: str | Path) -> ProductionPipeline:
        """Read a file written by ``save``. Unpickling can run code: load only your own files."""
        loaded = cls()
        loaded.pipeline_ = ModelSerializer.load(path)
        loaded.metadata_ = ModelSerializer.load_metadata(path)["metadata"]
        loaded.model = clone(loaded.pipeline_.named_steps["model"])
        loaded.imputer_strategy = loaded.metadata_["imputer_strategy"]
        return loaded


def main() -> None:
    print("Chapter 15, Exercise 7: production pipeline")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    production = ProductionPipeline().fit(X_train, y_train, feature_names=HEART_FEATURES)
    print("\nWhat the pipeline remembers about its training run:")
    for key, value in production.metadata_.items():
        print(f"  {key:<17} {value}")

    print("\nTest metrics (60 patients):")
    for name, value in production.evaluate(X_test, y_test).items():
        print(f"  {name:<17} {value if isinstance(value, list) else format(value, '.4f')}")

    path = production.save(OUTPUT_DIR / "heart_pipeline.pkl")
    loaded = ProductionPipeline.load(path)
    same = np.array_equal(loaded.predict_proba(X_test), production.predict_proba(X_test))
    print(f"\nSaved to {path.as_posix()} and loaded again: identical probabilities: {same}")

    chol = HEART_FEATURES.index("chol")
    with_gap = X_test[:3].copy()
    with_gap[:, chol] = np.nan
    fill = loaded.pipeline_.named_steps["imputer"].transform(with_gap)[0, chol]
    print(f"\nThree patients without a cholesterol reading (gap filled with {fill:.1f} mg/dL):")
    print(f"  P(disease) with the reading:    {loaded.predict_proba(X_test[:3])[:, 1].round(3)}")
    print(f"  P(disease) without the reading: {loaded.predict_proba(with_gap)[:, 1].round(3)}")

    try:
        loaded.predict(X_test[:, :-1])
    except ValueError as error:
        print(f"\nA table without the last column is refused:\n  ValueError: {error}")


if __name__ == "__main__":
    main()
